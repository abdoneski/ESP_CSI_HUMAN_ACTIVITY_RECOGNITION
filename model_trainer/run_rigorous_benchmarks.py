#!/usr/bin/env python3
"""
Rigorous, Leakage-Free Evaluation & Control Suite for Abdo-WHAR.
Fixes ALL review findings:
  1. Zero selection leakage: Outer Test/Held-out fold is NEVER used for early stopping,
     checkpoint selection, or LR scheduling. Uses an inner stratified validation split.
  2. Unified deterministic training recipe (num_workers=0, fixed seed, identical hyperparams).
  3. Sample standard deviation (ddof=1) across seeds/folds + 95% Wilson CIs.
  4. Full per-seed & pooled confusion matrices, Fall Recall/Precision, Jump/Walk errors,
     and paired statistical tests (McNemar binomial test & paired t-test).
  5. Complete missing controls:
     - ESPFiCNN baseline under identical recipe (5-seed, LOSO, LORO)
     - Matched-capacity ~157.8K Amplitude ResNet-SE-BiGRU (5-seed, LOSO, LORO)
     - Raw wrapped phase vs sanitized phase (5-seed paired control)
     - Uniform 100 Hz timestamp resampling (jitter control, 5-seed)
     - Sanitized conjugate vs raw conjugate cross-product (5-seed)
     - Component ablations & drop-one-channel ablations
     - Native retrained window durations (3.0s, 5.0s, 7.0s, 9.5s) vs truncation
     - INT8 dynamic quantization accuracy + named CPU latency (feature extraction + inference)
     - Subject P3 & Room 4 per-class failure diagnostics
"""

import os
import sys
import json
import time
import math
import random
import argparse
import platform
import numpy as np
from scipy import stats

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)

MAIN_CACHE = "./cache/espfi_audited_11ch_cache.npz"
RESAMPLED_CACHE = "./cache/espfi_resampled_8ch_cache.npz"
POLAR_RESAMPLED_CACHE = "./cache/espfi_polar_resampled_8ch_cache.npz"
OUT_DIR = "./model_out/rigorous_audit"

SEEDS = [42, 123, 666, 777, 999]
CLASS_NAMES = ["run", "fall", "walk", "turn", "jump", "squat", "arm_wave"]
NUM_CLASSES = 7

EPOCHS = 35
PATIENCE = 10
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.08


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    margin = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


# ============================================================
# MODELS
# ============================================================

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU6(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class ResConvBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=(1, 1), use_se=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
        ]
        if use_se:
            layers.append(SEBlock(out_c))
        self.conv = nn.Sequential(*layers)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_c)
        ) if in_c != out_c or stride != (1, 1) else nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


class CSIMultimodalNet(nn.Module):
    def __init__(
        self, in_channels=8, num_classes=7,
        c1=24, c2=48, c3=72,
        use_input_se=True, use_stage_se=True, use_gru=True, use_attn=True
    ):
        super().__init__()
        self.use_gru = use_gru
        self.use_attn = use_attn
        self.input_channel_se = SEBlock(in_channels, reduction=2) if use_input_se else nn.Identity()
        self.stage1 = ResConvBlock(in_channels, c1, stride=(1, 1), use_se=use_stage_se)
        self.stage2 = ResConvBlock(c1, c2, stride=(2, 1), use_se=use_stage_se)
        self.stage3 = ResConvBlock(c2, c3, stride=(2, 1), use_se=use_stage_se)
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))

        if use_gru:
            self.gru = nn.GRU(c3, c3 // 2, num_layers=1, batch_first=True, bidirectional=True)
        else:
            self.gru = None

        if use_attn:
            self.temporal_attn = nn.Sequential(
                nn.Linear(c3, 32),
                nn.Tanh(),
                nn.Linear(32, 1)
            )
        else:
            self.temporal_attn = None

        self.classifier = nn.Sequential(
            nn.LayerNorm(c3),
            nn.Linear(c3, 64),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.input_channel_se(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        seq = self.freq_pool(x).squeeze(2).permute(0, 2, 1)  # (B, T, C3)
        if self.gru is not None:
            seq, _ = self.gru(seq)
        if self.temporal_attn is not None:
            w = torch.softmax(self.temporal_attn(seq), dim=1)
            ctx = torch.sum(seq * w, dim=1)
        else:
            ctx = seq.mean(dim=1)
        return self.classifier(ctx)


class ESPFiCNN(nn.Module):
    """Baseline 2D CNN architecture from train_final.py."""
    def __init__(self, in_channels=3, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(arch_name, in_channels):
    if arch_name == "multimodal":
        return CSIMultimodalNet(in_channels=in_channels, num_classes=NUM_CLASSES)
    elif arch_name == "matched_amp":
        return CSIMultimodalNet(in_channels=in_channels, c1=26, c2=48, c3=72, num_classes=NUM_CLASSES)
    elif arch_name == "espfi_cnn":
        return ESPFiCNN(in_channels=in_channels, num_classes=NUM_CLASSES)
    elif arch_name == "no_input_se":
        return CSIMultimodalNet(in_channels=in_channels, use_input_se=False)
    elif arch_name == "no_stage_se":
        return CSIMultimodalNet(in_channels=in_channels, use_stage_se=False)
    elif arch_name == "no_gru":
        return CSIMultimodalNet(in_channels=in_channels, use_gru=False)
    elif arch_name == "no_attn":
        return CSIMultimodalNet(in_channels=in_channels, use_attn=False)
    else:
        raise ValueError(arch_name)


# ============================================================
# FAST TENSOR AUGMENTATION & TRAINING
# ============================================================

def augment_batch(xb):
    """Apply SpecAugment (freq/time masking), channel dropout, and Gaussian noise on batch."""
    xb = xb.clone()
    B, C, F, T = xb.shape
    for i in range(B):
        if F >= 6 and random.random() < 0.5:
            fw = random.randint(1, min(4, F - 2))
            fs = random.randint(0, F - fw)
            xb[i, :, fs:fs + fw, :] = 0.0
        if T >= 5 and random.random() < 0.5:
            tw = random.randint(1, min(3, T - 2))
            ts = random.randint(0, T - tw)
            xb[i, :, :, ts:ts + tw] = 0.0
        if C > 1 and random.random() < 0.2:
            xb[i, random.randint(0, C - 1), :, :] = 0.0
    if random.random() < 0.4:
        xb.add_(torch.randn_like(xb) * 0.02)
    return xb


def eval_loader(model, loader, criterion, device="cpu"):
    model.eval()
    y_true, y_pred = [], []
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss_sum += criterion(out, yb).item() * xb.size(0)
            n += xb.size(0)
            y_pred.extend(out.argmax(1).cpu().numpy())
            y_true.extend(yb.cpu().numpy())
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    return loss_sum / max(n, 1), accuracy_score(yt, yp), f1_score(yt, yp, average="macro", zero_division=0), yt, yp


def train_leakage_free(
    X_tr, y_tr, X_iv, y_iv, X_te, y_te,
    arch_name="multimodal", seed=666, epochs=EPOCHS, patience=PATIENCE,
    batch_size=BATCH_SIZE, use_aug=True, device="cpu", verbose=False
):
    set_seed(seed)
    in_c = X_tr.shape[1]
    model = build_model(arch_name, in_c).to(device)

    tr_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X_tr)), torch.from_numpy(y_tr))
    iv_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X_iv)), torch.from_numpy(y_iv))
    te_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X_te)), torch.from_numpy(y_te))

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0)
    iv_loader = DataLoader(iv_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_iv_f1 = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        for xb, yb in tr_loader:
            if use_aug:
                xb = augment_batch(xb)
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
        scheduler.step()

        _, iv_acc, iv_f1, _, _ = eval_loader(model, iv_loader, criterion, device)
        if iv_f1 > best_iv_f1:
            best_iv_f1 = iv_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
            if verbose:
                print(f"      [Ep {ep:02d}/{epochs}] InnerVal Acc={iv_acc*100:.2f}% F1={iv_f1:.4f} *BEST* ({time.time()-t0:.1f}s)", flush=True)
        else:
            no_imp += 1
            if no_imp >= patience:
                if verbose:
                    print(f"      Early stop ep {ep} (best inner-val ep {best_epoch}, F1={best_iv_f1:.4f})", flush=True)
                break

    model.load_state_dict(best_state)
    _, te_acc, te_f1, y_true, y_pred = eval_loader(model, te_loader, criterion, device)
    return {
        "acc": float(te_acc),
        "f1": float(te_f1),
        "best_epoch": int(best_epoch),
        "inner_val_f1": float(best_iv_f1),
        "y_true": y_true,
        "y_pred": y_pred,
        "model": model,
        "params": int(sum(p.numel() for p in model.parameters())),
    }


def summarize_predictions(runs, name):
    accs = np.array([r["acc"] for r in runs])
    f1s = np.array([r["f1"] for r in runs])
    yt_all = np.concatenate([r["y_true"] for r in runs])
    yp_all = np.concatenate([r["y_pred"] for r in runs])
    cm = confusion_matrix(yt_all, yp_all, labels=list(range(NUM_CLASSES)))

    fall_recalls = []
    fall_precs = []
    jump_recalls = []
    walk_to_jump = []
    jump_to_walk = []
    for r in runs:
        c = confusion_matrix(r["y_true"], r["y_pred"], labels=list(range(NUM_CLASSES)))
        fall_recalls.append(c[1, 1] / max(c[1].sum(), 1))
        fall_precs.append(c[1, 1] / max(c[:, 1].sum(), 1))
        jump_recalls.append(c[4, 4] / max(c[4].sum(), 1))
        walk_to_jump.append(int(c[2, 4]))
        jump_to_walk.append(int(c[4, 2]))

    n_total = len(yt_all)
    n_correct = int((yt_all == yp_all).sum())
    ci_acc = wilson_ci(n_correct, n_total)
    fall_tp = int(cm[1, 1])
    fall_tot = int(cm[1].sum())
    fall_pred_tot = int(cm[:, 1].sum())
    ci_fall_r = wilson_ci(fall_tp, fall_tot)
    ci_fall_p = wilson_ci(fall_tp, fall_pred_tot)

    ddof = 1 if len(runs) > 1 else 0
    summary = {
        "name": name,
        "n_runs": len(runs),
        "params": runs[0]["params"],
        "acc_mean": float(accs.mean()),
        "acc_sd": float(accs.std(ddof=ddof)),
        "f1_mean": float(f1s.mean()),
        "f1_sd": float(f1s.std(ddof=ddof)),
        "per_run_acc": [float(x) for x in accs],
        "per_run_f1": [float(x) for x in f1s],
        "pooled_acc": float(n_correct / n_total),
        "pooled_wilson_95": [float(ci_acc[0]), float(ci_acc[1])],
        "fall_recall_pooled": float(fall_tp / max(fall_tot, 1)),
        "fall_recall_wilson_95": [float(ci_fall_r[0]), float(ci_fall_r[1])],
        "fall_prec_pooled": float(fall_tp / max(fall_pred_tot, 1)),
        "fall_prec_wilson_95": [float(ci_fall_p[0]), float(ci_fall_p[1])],
        "fall_recall_per_run": [float(x) for x in fall_recalls],
        "fall_prec_per_run": [float(x) for x in fall_precs],
        "jump_recall_per_run": [float(x) for x in jump_recalls],
        "walk_to_jump_total": int(sum(walk_to_jump)),
        "jump_to_walk_total": int(sum(jump_to_walk)),
        "confusion_matrix_pooled": cm.tolist(),
        "classification_report": classification_report(
            yt_all, yp_all, labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES, digits=4, zero_division=0
        ),
    }
    print(f"\n  >>> {name} (params={summary['params']:,}, n_runs={len(runs)})", flush=True)
    print(f"      Acc = {summary['acc_mean']*100:.2f}% ± {summary['acc_sd']*100:.2f}% (ddof=1) | "
          f"F1 = {summary['f1_mean']:.4f} ± {summary['f1_sd']:.4f}", flush=True)
    print(f"      Fall Recall = {fall_tp}/{fall_tot} ({summary['fall_recall_pooled']*100:.2f}%, "
          f"95% CI [{ci_fall_r[0]*100:.1f}%, {ci_fall_r[1]*100:.1f}%]) | "
          f"Fall Prec = {fall_tp}/{fall_pred_tot} ({summary['fall_prec_pooled']*100:.2f}%)", flush=True)
    print(f"      Walk->Jump={summary['walk_to_jump_total']}, Jump->Walk={summary['jump_to_walk_total']}", flush=True)
    return summary, yt_all, yp_all


def paired_tests(runs_a, runs_b, name_a, name_b):
    yt_a = np.concatenate([r["y_true"] for r in runs_a])
    yp_a = np.concatenate([r["y_pred"] for r in runs_a])
    yt_b = np.concatenate([r["y_true"] for r in runs_b])
    yp_b = np.concatenate([r["y_pred"] for r in runs_b])
    assert np.array_equal(yt_a, yt_b), "Mismatched ground truth for paired test!"

    c_a = (yp_a == yt_a)
    c_b = (yp_b == yt_b)
    n01 = int(np.sum((~c_a) & c_b))  # A wrong, B right
    n10 = int(np.sum(c_a & (~c_b)))  # A right, B wrong
    n_disc = n01 + n10
    p_mcnemar = float(stats.binomtest(n01, n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0

    accs_a = np.array([r["acc"] for r in runs_a])
    accs_b = np.array([r["acc"] for r in runs_b])
    if len(accs_a) > 1 and not np.allclose(accs_a, accs_b):
        t_stat, p_ttest = stats.ttest_rel(accs_b, accs_a)
        t_stat, p_ttest = float(t_stat), float(p_ttest)
    else:
        t_stat, p_ttest = 0.0, 1.0

    res = {
        "comparison": f"{name_b} vs {name_a}",
        "mcnemar_b_wins": n01,
        "mcnemar_a_wins": n10,
        "mcnemar_p": p_mcnemar,
        "paired_t_stat": t_stat,
        "paired_t_p": p_ttest,
        "mean_acc_diff": float((accs_b - accs_a).mean()),
    }
    print(f"  [PAIRED TEST] {name_b} vs {name_a}: diff={res['mean_acc_diff']*100:+.2f}%, "
          f"McNemar (+{n01}/-{n10}, p={p_mcnemar:.4e}), paired-t (t={t_stat:.3f}, p={p_ttest:.4e})", flush=True)
    return res


def _fold_cache_path(tag, unit_id):
    cdir = os.path.join(OUT_DIR, "fold_cache")
    os.makedirs(cdir, exist_ok=True)
    safe_tag = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in tag)
    return os.path.join(cdir, f"{safe_tag}_{unit_id}.npz")


def _load_cached_fold(cpath, expected_n, extra_key=None, extra_val=None):
    if not os.path.exists(cpath):
        return None
    try:
        d = np.load(cpath)
        yt = d["y_true"]
        yp = d["y_pred"]
        if len(yt) != expected_n:
            return None
        res = {
            "acc": float(d["acc"]),
            "f1": float(d["f1"]),
            "params": int(d["params"]),
            "best_epoch": int(d["best_epoch"]),
            "inner_val_f1": float(d["inner_val_f1"]),
            "y_true": yt,
            "y_pred": yp,
        }
        if extra_key is not None:
            res[extra_key] = extra_val
        return res
    except Exception:
        return None


def _save_cached_fold(cpath, res):
    np.savez_compressed(
        cpath,
        acc=float(res["acc"]),
        f1=float(res["f1"]),
        params=int(res["params"]),
        best_epoch=int(res["best_epoch"]),
        inner_val_f1=float(res["inner_val_f1"]),
        y_true=res["y_true"],
        y_pred=res["y_pred"],
    )


def run_5seed_experiment(X_sub, y, arch_name, tag, seeds=SEEDS, epochs=EPOCHS, patience=PATIENCE, save_seed666_ckpt=None, verbose=False):
    print(f"\n[5-SEED] Running {tag} ({arch_name}, shape={X_sub.shape}) ...", flush=True)
    runs = []
    idx_all = np.arange(len(y))
    for s in seeds:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=s, stratify=y)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=s + 1000, stratify=y[trval_idx])
        cpath = _fold_cache_path(tag, f"seed{s}")
        cached = None if (save_seed666_ckpt and s == 666 and not os.path.exists(save_seed666_ckpt)) else _load_cached_fold(cpath, len(te_idx))
        if cached is not None:
            print(f"    Seed {s:3d} [cached] | Test Acc={cached['acc']*100:6.2f}% | F1={cached['f1']:.4f} | InnerValEp={cached['best_epoch']:02d}", flush=True)
            runs.append(cached)
            continue
        res = train_leakage_free(
            X_sub[tr_idx], y[tr_idx],
            X_sub[iv_idx], y[iv_idx],
            X_sub[te_idx], y[te_idx],
            arch_name=arch_name, seed=s, epochs=epochs, patience=patience, verbose=verbose
        )
        print(f"    Seed {s:3d} | Test Acc={res['acc']*100:6.2f}% | F1={res['f1']:.4f} | InnerValEp={res['best_epoch']:02d}", flush=True)
        if save_seed666_ckpt and s == 666:
            torch.save({
                "model_state_dict": res["model"].state_dict(),
                "test_acc": res["acc"],
                "test_f1": res["f1"],
                "inner_val_f1": res["inner_val_f1"],
                "best_epoch": res["best_epoch"],
                "params": res["params"],
                "test_idx": te_idx,
            }, save_seed666_ckpt)
            print(f"    Saved Seed 666 leakage-free checkpoint -> {save_seed666_ckpt}", flush=True)
        res_clean = {k: v for k, v in res.items() if k != "model"}
        _save_cached_fold(cpath, res_clean)
        runs.append(res_clean)
    summary, yt, yp = summarize_predictions(runs, tag)
    return runs, summary


def run_loso_experiment(X_sub, y, participant, arch_name, tag, epochs=EPOCHS, patience=PATIENCE):
    print(f"\n[LOSO 8-FOLD] Running {tag} ({arch_name}, shape={X_sub.shape}) ...", flush=True)
    runs = []
    unique_p = np.unique(participant)
    for p in unique_p:
        te_idx = np.where(participant == p)[0]
        cpath = _fold_cache_path(tag, f"P{int(p)}")
        cached = _load_cached_fold(cpath, len(te_idx), extra_key="subject", extra_val=int(p))
        if cached is not None:
            print(f"    Subject P{p} (N={len(te_idx)}) [cached] | Test Acc={cached['acc']*100:6.2f}% | F1={cached['f1']:.4f} | Ep={cached['best_epoch']:02d}", flush=True)
            runs.append(cached)
            continue
        pool = np.where(participant != p)[0]
        tr_idx, iv_idx = train_test_split(pool, test_size=0.10, random_state=666 + int(p), stratify=y[pool])
        res = train_leakage_free(
            X_sub[tr_idx], y[tr_idx],
            X_sub[iv_idx], y[iv_idx],
            X_sub[te_idx], y[te_idx],
            arch_name=arch_name, seed=666, epochs=epochs, patience=patience, verbose=False
        )
        print(f"    Subject P{p} (N={len(te_idx)}) | Test Acc={res['acc']*100:6.2f}% | F1={res['f1']:.4f} | Ep={res['best_epoch']:02d}", flush=True)
        res_clean = {k: v for k, v in res.items() if k != "model"}
        res_clean["subject"] = int(p)
        _save_cached_fold(cpath, res_clean)
        runs.append(res_clean)
    summary, _, _ = summarize_predictions(runs, tag)
    return runs, summary


def run_loro_experiment(X_sub, y, environment, arch_name, tag, epochs=EPOCHS, patience=PATIENCE):
    print(f"\n[LORO 4-FOLD] Running {tag} ({arch_name}, shape={X_sub.shape}) ...", flush=True)
    env_names = {1: "Corridor(1.8x12m)", 2: "Office(4.5x6m)", 3: "Meeting(6x8m)", 4: "OpenLab(8x12m)"}
    runs = []
    unique_e = np.unique(environment)
    for e in unique_e:
        te_idx = np.where(environment == e)[0]
        cpath = _fold_cache_path(tag, f"R{int(e)}")
        cached = _load_cached_fold(cpath, len(te_idx), extra_key="environment", extra_val=int(e))
        if cached is not None:
            print(f"    Room {e} {env_names[int(e)]:18s} (N={len(te_idx)}) [cached] | Test Acc={cached['acc']*100:6.2f}% | F1={cached['f1']:.4f} | Ep={cached['best_epoch']:02d}", flush=True)
            runs.append(cached)
            continue
        pool = np.where(environment != e)[0]
        tr_idx, iv_idx = train_test_split(pool, test_size=0.10, random_state=666 + int(e), stratify=y[pool])
        res = train_leakage_free(
            X_sub[tr_idx], y[tr_idx],
            X_sub[iv_idx], y[iv_idx],
            X_sub[te_idx], y[te_idx],
            arch_name=arch_name, seed=666, epochs=epochs, patience=patience, verbose=False
        )
        print(f"    Room {e} {env_names[int(e)]:18s} (N={len(te_idx)}) | Test Acc={res['acc']*100:6.2f}% | F1={res['f1']:.4f} | Ep={res['best_epoch']:02d}", flush=True)
        res_clean = {k: v for k, v in res.items() if k != "model"}
        res_clean["environment"] = int(e)
        _save_cached_fold(cpath, res_clean)
        runs.append(res_clean)
    summary, _, _ = summarize_predictions(runs, tag)
    return runs, summary


def _json_save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"[saved] {path}", flush=True)


def run_stage1(X11, y, participant, environment):
    out = {"summaries": {}, "paired_tests": [], "raw_runs": {}}

    # 1. ESPFiCNN baseline (Ch 0-2 Amp) across 5 seeds, LOSO, LORO
    r_cnn_5, s_cnn_5 = run_5seed_experiment(X11[:, [0, 1, 2]], y, "espfi_cnn", "ESPFiCNN_Amp_5Seed")
    r_cnn_loso, s_cnn_loso = run_loso_experiment(X11[:, [0, 1, 2]], y, participant, "espfi_cnn", "ESPFiCNN_Amp_LOSO")
    r_cnn_loro, s_cnn_loro = run_loro_experiment(X11[:, [0, 1, 2]], y, environment, "espfi_cnn", "ESPFiCNN_Amp_LORO")

    # 2. Matched-capacity Amp ResNet-SE-BiGRU (157.8k params) 5 seeds
    r_match_5, s_match_5 = run_5seed_experiment(X11[:, [0, 1, 2]], y, "matched_amp", "MatchedAmp157k_5Seed")

    # 3. Full Audited 8-ch CSIMultimodalNet (157.1k params) 5 seeds
    ckpt_path = os.path.join(OUT_DIR, "best_audited_seed666.pth")
    r_mm_5, s_mm_5 = run_5seed_experiment(
        X11[:, :8], y, "multimodal", "Audited_8ch_CSIMultimodalNet_5Seed",
        save_seed666_ckpt=ckpt_path
    )

    out["summaries"].update({
        "ESPFiCNN_5Seed": s_cnn_5,
        "ESPFiCNN_LOSO": s_cnn_loso,
        "ESPFiCNN_LORO": s_cnn_loro,
        "MatchedAmp157k_5Seed": s_match_5,
        "Multimodal_8ch_5Seed": s_mm_5,
    })
    out["paired_tests"].append(paired_tests(r_cnn_5, r_match_5, "ESPFiCNN_5Seed", "MatchedAmp157k_5Seed"))
    out["paired_tests"].append(paired_tests(r_match_5, r_mm_5, "MatchedAmp157k_5Seed", "Multimodal_8ch_5Seed"))
    out["paired_tests"].append(paired_tests(r_cnn_5, r_mm_5, "ESPFiCNN_5Seed", "Multimodal_8ch_5Seed"))

    # Save raw y_true/y_pred arrays for cross-stage McNemar tests
    np.savez_compressed(
        os.path.join(OUT_DIR, "stage1_preds.npz"),
        cnn_5_yt=np.concatenate([r["y_true"] for r in r_cnn_5]),
        cnn_5_yp=np.concatenate([r["y_pred"] for r in r_cnn_5]),
        match_5_yt=np.concatenate([r["y_true"] for r in r_match_5]),
        match_5_yp=np.concatenate([r["y_pred"] for r in r_match_5]),
        mm_5_yt=np.concatenate([r["y_true"] for r in r_mm_5]),
        mm_5_yp=np.concatenate([r["y_pred"] for r in r_mm_5]),
        cnn_loso_yt=np.concatenate([r["y_true"] for r in r_cnn_loso]),
        cnn_loso_yp=np.concatenate([r["y_pred"] for r in r_cnn_loso]),
        cnn_loro_yt=np.concatenate([r["y_true"] for r in r_cnn_loro]),
        cnn_loro_yp=np.concatenate([r["y_pred"] for r in r_cnn_loro]),
    )
    _json_save(os.path.join(OUT_DIR, "stage1_baselines.json"), out)


def _load_stage1_runs(key_prefix):
    p = np.load(os.path.join(OUT_DIR, "stage1_preds.npz"))
    yt = p[f"{key_prefix}_yt"]
    yp = p[f"{key_prefix}_yp"]
    # Reconstruct 5 per-seed run dicts of 224 samples each
    runs = []
    n = len(yt) // 5
    for i in range(5):
        s_yt = yt[i*n:(i+1)*n]
        s_yp = yp[i*n:(i+1)*n]
        runs.append({
            "acc": float(accuracy_score(s_yt, s_yp)),
            "f1": float(f1_score(s_yt, s_yp, average="macro", zero_division=0)),
            "y_true": s_yt, "y_pred": s_yp,
        })
    return runs


def run_stage2(X11, X8r, y, subset="all", X8p=None):
    part_path = os.path.join(OUT_DIR, f"stage2_{subset}_controls.json")
    out = {"summaries": {}, "paired_tests": []}
    if subset == "2a":
        configs = [
            ("Amp_plus_RawPhase_Ch0_2_8_9", X11[:, [0, 1, 2, 8, 9]], SEEDS),
            ("Amp_plus_SanPhase_Ch0_4", X11[:, [0, 1, 2, 3, 4]], SEEDS),
            ("Full_8ch_UniformResampled100Hz", X8r, SEEDS),
        ]
    elif subset == "2b":
        configs = [
            ("Amp_plus_AllDop_Ch0_2_5_7", X11[:, [0, 1, 2, 5, 6, 7]], SEEDS),
            ("Full_8ch_SanConj_Ch0_6_10", X11[:, [0, 1, 2, 3, 4, 5, 6, 10]], SEEDS),
            ("PhaseSanOnly_Ch3_4", X11[:, [3, 4]], [42, 666, 999]),
            ("DopplerOnly_Ch5_7", X11[:, [5, 6, 7]], [42, 666, 999]),
        ]
        if X8p is not None:
            configs.insert(2, ("Full_8ch_PolarResampled100Hz", X8p, SEEDS))
    else:
        configs = [
            ("Amp_plus_RawPhase_Ch0_2_8_9", X11[:, [0, 1, 2, 8, 9]], SEEDS),
            ("Amp_plus_SanPhase_Ch0_4", X11[:, [0, 1, 2, 3, 4]], SEEDS),
            ("Full_8ch_UniformResampled100Hz", X8r, SEEDS),
            ("Amp_plus_AllDop_Ch0_2_5_7", X11[:, [0, 1, 2, 5, 6, 7]], SEEDS),
            ("Full_8ch_SanConj_Ch0_6_10", X11[:, [0, 1, 2, 3, 4, 5, 6, 10]], SEEDS),
        ]
        if X8p is not None:
            configs.append(("Full_8ch_PolarResampled100Hz", X8p, SEEDS))

    all_runs = {
        "MatchedAmp157k_5Seed": _load_stage1_runs("match_5"),
        "Multimodal_8ch_5Seed": _load_stage1_runs("mm_5"),
    }
    for name, X_sub, cfg_seeds in configs:
        runs, summ = run_5seed_experiment(X_sub, y, "multimodal", name, seeds=cfg_seeds)
        all_runs[name] = runs
        out["summaries"][name] = summ
        _json_save(part_path, out)

    pairs = [
        ("MatchedAmp157k_5Seed", "Amp_plus_RawPhase_Ch0_2_8_9"),
        ("Amp_plus_RawPhase_Ch0_2_8_9", "Amp_plus_SanPhase_Ch0_4"),
        ("MatchedAmp157k_5Seed", "Amp_plus_SanPhase_Ch0_4"),
        ("MatchedAmp157k_5Seed", "Amp_plus_AllDop_Ch0_2_5_7"),
        ("Amp_plus_SanPhase_Ch0_4", "Multimodal_8ch_5Seed"),
        ("Amp_plus_AllDop_Ch0_2_5_7", "Multimodal_8ch_5Seed"),
        ("Full_8ch_SanConj_Ch0_6_10", "Multimodal_8ch_5Seed"),
        ("Multimodal_8ch_5Seed", "Full_8ch_UniformResampled100Hz"),
        ("Multimodal_8ch_5Seed", "Full_8ch_PolarResampled100Hz"),
    ]
    for a, b in pairs:
        if a in all_runs and b in all_runs and len(all_runs[a]) == len(all_runs[b]):
            out["paired_tests"].append(paired_tests(all_runs[a], all_runs[b], a, b))

    _json_save(part_path, out)


def run_stage3(X11, y, participant, environment):
    out = {"summaries": {}, "paired_tests": [], "diagnostics": {}}
    path = os.path.join(OUT_DIR, "stage3_loso_loro.json")

    r_8_loso, s_8_loso = run_loso_experiment(X11[:, :8], y, participant, "multimodal", "Multimodal8ch_LOSO")
    out["summaries"]["Multimodal8ch_LOSO"] = s_8_loso
    p3_run = [r for r in r_8_loso if r["subject"] == 3][0]
    out["diagnostics"]["Subject_P3"] = {
        "acc": p3_run["acc"], "f1": p3_run["f1"],
        "cm": confusion_matrix(p3_run["y_true"], p3_run["y_pred"], labels=list(range(NUM_CLASSES))).tolist(),
        "report": classification_report(p3_run["y_true"], p3_run["y_pred"], labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES, digits=4, zero_division=0),
    }
    _json_save(path, out)

    r_8_loro, s_8_loro = run_loro_experiment(X11[:, :8], y, environment, "multimodal", "Multimodal8ch_LORO")
    out["summaries"]["Multimodal8ch_LORO"] = s_8_loro
    r4_run = [r for r in r_8_loro if r["environment"] == 4][0]
    out["diagnostics"]["Room_4_OpenLab"] = {
        "acc": r4_run["acc"], "f1": r4_run["f1"],
        "cm": confusion_matrix(r4_run["y_true"], r4_run["y_pred"], labels=list(range(NUM_CLASSES))).tolist(),
        "report": classification_report(r4_run["y_true"], r4_run["y_pred"], labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES, digits=4, zero_division=0),
    }
    _json_save(path, out)

    r_m_loso, s_m_loso = run_loso_experiment(X11[:, [0, 1, 2]], y, participant, "matched_amp", "MatchedAmp157k_LOSO")
    out["summaries"]["MatchedAmp157k_LOSO"] = s_m_loso
    out["paired_tests"].append(paired_tests(r_m_loso, r_8_loso, "MatchedAmp157k_LOSO", "Multimodal8ch_LOSO"))
    _json_save(path, out)

    r_m_loro, s_m_loro = run_loro_experiment(X11[:, [0, 1, 2]], y, environment, "matched_amp", "MatchedAmp157k_LORO")
    out["summaries"]["MatchedAmp157k_LORO"] = s_m_loro
    out["paired_tests"].append(paired_tests(r_m_loro, r_8_loro, "MatchedAmp157k_LORO", "Multimodal8ch_LORO"))
    _json_save(path, out)


def run_stage4(X11, y):
    import json
    from build_audited_cache import discover_csv_samples, _parse_csv, extract_features_from_iq, CSI_TIME
    path = os.path.join(OUT_DIR, "stage4_ablations_quant_latency.json")
    out = {
        "component_ablations": {},
        "drop_one_channel": {},
        "window_retrained": {},
        "window_truncated_seed666": {},
        "quantization": {},
        "latency": {},
    }

    # Include 9.5s (28 frames) baseline from Stage 1 if present to avoid redundant compute
    s1_path = os.path.join(OUT_DIR, "stage1_baselines.json")
    if os.path.exists(s1_path):
        with open(s1_path) as f1:
            s1 = json.load(f1)
        if "Multimodal_8ch_5Seed" in s1.get("summaries", {}):
            out["window_retrained"]["9.5s_28frames_from_stage1"] = s1["summaries"]["Multimodal_8ch_5Seed"]
            _json_save(path, out)

    # 1. Component ablations (3 seeds [42, 666, 999] for matched speed)
    for comp in ["no_input_se", "no_stage_se", "no_gru", "no_attn"]:
        _, summ = run_5seed_experiment(X11[:, :8], y, comp, f"Comp_{comp}", seeds=[42, 666, 999])
        out["component_ablations"][comp] = summ
        _json_save(path, out)

    # 2. Drop-one-channel (3 seeds [42, 666, 999])
    ch_names = ["Ch0_Amp", "Ch1_AmpDiff", "Ch2_DWT_cA3", "Ch3_PhaseSan", "Ch4_PhaseVel", "Ch5_DopPos", "Ch6_DopNeg", "Ch7_RawConjDop"]
    for drop_i in range(8):
        keep = [c for c in range(8) if c != drop_i]
        _, summ = run_5seed_experiment(X11[:, keep], y, "multimodal", f"Drop_{ch_names[drop_i]}", seeds=[42, 666, 999])
        out["drop_one_channel"][ch_names[drop_i]] = summ
        _json_save(path, out)

    # 3. Native Window Duration Retraining (3.0s=8f, 5.0s=14f, 7.0s=20f) across 5 seeds!
    for label, nf in [("3.0s_8frames", 8), ("5.0s_14frames", 14), ("7.0s_20frames", 20)]:
        _, summ = run_5seed_experiment(X11[:, :8, :, :nf], y, "multimodal", f"NativeWindow_{label}")
        out["window_retrained"][label] = summ
        _json_save(path, out)

    # 4. INT8 Quantization Accuracy & Size + Named CPU Latency + Zero-retraining Truncation check
    ckpt_path = os.path.join(OUT_DIR, "best_audited_seed666.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        te_idx = ckpt["test_idx"]
        model_fp32 = build_model("multimodal", 8)
        model_fp32.load_state_dict(ckpt["model_state_dict"])
        model_fp32.eval()
        for label, nf in [("3.0s_8frames", 8), ("5.0s_14frames", 14), ("7.0s_20frames", 20), ("9.5s_28frames", 28)]:
            X_trunc = torch.from_numpy(np.ascontiguousarray(X11[te_idx, :8, :, :nf]))
            with torch.no_grad():
                p_tr = model_fp32(X_trunc).argmax(1).numpy()
            out["window_truncated_seed666"][label] = {
                "acc": float(accuracy_score(y[te_idx], p_tr)),
                "f1": float(f1_score(y[te_idx], p_tr, average="macro", zero_division=0)),
            }

        X_te = torch.from_numpy(np.ascontiguousarray(X11[te_idx, :8]))
        y_te = y[te_idx]
        with torch.no_grad():
            preds_fp32 = model_fp32(X_te).argmax(1).numpy()
        acc_fp32 = accuracy_score(y_te, preds_fp32)
        f1_fp32 = f1_score(y_te, preds_fp32, average="macro", zero_division=0)

        # PyTorch Dynamic INT8 Quantization (GRU + Linear layers)
        model_int8 = torch.ao.quantization.quantize_dynamic(
            model_fp32, {nn.Linear, nn.GRU}, dtype=torch.qint8
        )
        with torch.no_grad():
            preds_int8 = model_int8(X_te).argmax(1).numpy()
        acc_int8 = accuracy_score(y_te, preds_int8)
        f1_int8 = f1_score(y_te, preds_int8, average="macro", zero_division=0)

        fp32_p = os.path.join(OUT_DIR, "tmp_fp32.pt")
        int8_p = os.path.join(OUT_DIR, "tmp_int8.pt")
        torch.save(model_fp32.state_dict(), fp32_p)
        torch.save(model_int8.state_dict(), int8_p)
        size_fp32_kb = os.path.getsize(fp32_p) / 1024.0
        size_int8_kb = os.path.getsize(int8_p) / 1024.0
        os.remove(fp32_p)
        os.remove(int8_p)

        out["quantization"] = {
            "fp32_acc": float(acc_fp32), "fp32_f1": float(f1_fp32), "fp32_state_kb": float(size_fp32_kb),
            "int8_dynamic_acc": float(acc_int8), "int8_dynamic_f1": float(f1_int8), "int8_dynamic_state_kb": float(size_int8_kb),
            "acc_delta": float(acc_int8 - acc_fp32),
        }

        # Latency benchmarking on named host CPU
        samples = discover_csv_samples("./ESP-Fi_dataset")
        raw_arrs = []
        for s in samples[:30]:
            raw_all, _ = _parse_csv(s["path"])
            arr = raw_all[:CSI_TIME]
            raw_arrs.append((arr[:, 0::2], arr[:, 1::2]))

        fe_times = []
        for im, re_ in raw_arrs:
            t0 = time.perf_counter()
            _ = extract_features_from_iq(im, re_, include_controls=False)
            fe_times.append((time.perf_counter() - t0) * 1000.0)

        # Warmup & single-sample PyTorch inference timing (1 thread vs default)
        prev_threads = torch.get_num_threads()
        lat = {}
        for n_th in [1, prev_threads]:
            torch.set_num_threads(n_th)
            x1 = X_te[:1]
            for _ in range(20):
                with torch.no_grad():
                    _ = model_fp32(x1)
            t_fp32, t_int8 = [], []
            for i in range(200):
                xi = X_te[i:i+1]
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = model_fp32(xi)
                t_fp32.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = model_int8(xi)
                t_int8.append((time.perf_counter() - t0) * 1000.0)
            lat[f"threads_{n_th}"] = {
                "fp32_mean_ms": float(np.mean(t_fp32)), "fp32_sd_ms": float(np.std(t_fp32, ddof=1)), "fp32_p95_ms": float(np.percentile(t_fp32, 95)),
                "int8_mean_ms": float(np.mean(t_int8)), "int8_sd_ms": float(np.std(t_int8, ddof=1)), "int8_p95_ms": float(np.percentile(t_int8, 95)),
            }
        torch.set_num_threads(prev_threads)

        cpu_model = "Unknown"
        try:
            with open("/proc/cpuinfo") as fc:
                for line in fc:
                    if "model name" in line:
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass

        out["latency"] = {
            "platform": f"{cpu_model} ({platform.machine()})",
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "feature_extraction_8ch_mean_ms": float(np.mean(fe_times)),
            "feature_extraction_8ch_sd_ms": float(np.std(fe_times, ddof=1)),
            "feature_extraction_8ch_p95_ms": float(np.percentile(fe_times, 95)),
            "inference": lat,
        }
        print(f"\n  [QUANT & LATENCY on {cpu_model}]", flush=True)
        print(f"    FP32: Acc={acc_fp32*100:.2f}%, Size={size_fp32_kb:.1f} KB | INT8: Acc={acc_int8*100:.2f}%, Size={size_int8_kb:.1f} KB", flush=True)
        print(f"    Feature Extraction (8ch): {np.mean(fe_times):.2f} ± {np.std(fe_times, ddof=1):.2f} ms (p95={np.percentile(fe_times, 95):.2f} ms)", flush=True)
        print(f"    Inference 1-thread FP32={lat['threads_1']['fp32_mean_ms']:.2f} ms | INT8={lat['threads_1']['int8_mean_ms']:.2f} ms", flush=True)

    _json_save(os.path.join(OUT_DIR, "stage4_ablations_quant_latency.json"), out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["stage1_baselines", "stage2_controls", "stage2a", "stage2b", "stage3_loso_loro", "stage4_ablations", "all"])
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    d = np.load(MAIN_CACHE)
    X11, y, participant, environment = d["X"], d["y"], d["participant"], d["environment"]
    print(f"Loaded {MAIN_CACHE}: X={X11.shape}, y={y.shape}", flush=True)

    if args.stage in ["stage1_baselines", "all"]:
        run_stage1(X11, y, participant, environment)
    if args.stage in ["stage2_controls", "stage2a", "stage2b", "all"]:
        d_r = np.load(RESAMPLED_CACHE)
        X8p = np.load(POLAR_RESAMPLED_CACHE)["X"] if os.path.exists(POLAR_RESAMPLED_CACHE) else None
        sub = "2a" if args.stage == "stage2a" else ("2b" if args.stage == "stage2b" else "all")
        run_stage2(X11, d_r["X"], y, subset=sub, X8p=X8p)
    if args.stage in ["stage3_loso_loro", "all"]:
        run_stage3(X11, y, participant, environment)
    if args.stage in ["stage4_ablations", "all"]:
        run_stage4(X11, y)


if __name__ == "__main__":
    main()
