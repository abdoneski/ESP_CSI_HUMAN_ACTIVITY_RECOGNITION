#!/usr/bin/env python3
"""
Intermediate Subcarrier Pareto (K in {1, 4, 8, 16, 26, 52}) &
Learned Differential Subcarrier Selector (SubcarrierSelectorNet + STE Top-K)
for IEEE IoT-J Hardware-Aware Co-Design Paper.

Supports Windows + AMD GPUs (torch-directml), NVIDIA CUDA, and multi-core CPU:
  1. plug_and_play : Evaluates UniformK, VarTopK (Armenta-Garcia et al., Sensors 2025),
                     and LearnedGateK using the 5 frozen audited CSIMultimodalNet
                     checkpoints (best_audited_seed{42,123,666,777,999}.pth).
  2. full_retrain  : Trains CSIMultimodalNet from scratch per K and per seed under the
                     EXACT 5-seed leakage-free split (train=1792, val=224, test=224),
                     plus 4-fold LORO (cross-room) for K in {4, 8, 16}.

If ./cache/espfi_per_sc_stft_fp16.npy is missing (e.g., fresh clone on Windows),
it is automatically extracted from --data-dir using ProcessPoolExecutor.
"""

import os
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pywt
from scipy import stats
from scipy.signal import stft
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import build_audited_cache as bac
import run_rigorous_benchmarks as rrb

OUT_DIR = os.path.join(".", "model_out", "rigorous_audit")
CACHE_DIR = os.path.join(".", "cache")
SC_MAG_NPY = os.path.join(CACHE_DIR, "espfi_per_sc_stft_fp16.npy")
SC_META_NPZ = os.path.join(CACHE_DIR, "espfi_per_sc_meta.npz")
OUT_JSON = os.path.join(OUT_DIR, "exp_subcarrier_pareto_learned.json")

SEEDS = [42, 123, 666, 777, 999]
KS = [1, 4, 8, 16, 26]
LORO_KS = [4, 8, 16]


# ==============================================================================
# Per-Subcarrier STFT & Pre-FFT Descriptor Extraction (Windows Spawn Safe)
# ==============================================================================

def _stft_real_per_sc(sig_tx52):
    """sig_tx52: (950, 52) -> magnitudes (52, 33, 28) BEFORE log1p."""
    _, _, Z = stft(
        sig_tx52, fs=100.0, window="hann",
        nperseg=bac.STFT_NPERSEG, noverlap=bac.STFT_NOVERLAP, nfft=bac.STFT_NFFT,
        boundary=None, padded=False, return_onesided=True, axis=0,
    )
    return np.abs(Z).transpose(1, 0, 2).astype(np.float32)


def _stft_complex_per_sc(sig_cx52):
    """sig_cx52: (950, 52) -> pos, neg, bi magnitudes (52, 33, 28)."""
    _, _, Z = stft(
        sig_cx52, fs=100.0, window="hann",
        nperseg=bac.STFT_NPERSEG, noverlap=bac.STFT_NOVERLAP, nfft=bac.STFT_NFFT,
        boundary=None, padded=False, return_onesided=False, axis=0,
    )
    Z_shift = np.fft.fftshift(Z, axes=0)
    pos_idx = np.r_[np.arange(32, 64), 0]
    neg_idx = np.r_[np.arange(32, 0, -1), 0]
    pos = np.abs(Z_shift[pos_idx, :, :]).transpose(1, 0, 2).astype(np.float32)
    neg = np.abs(Z_shift[neg_idx, :, :]).transpose(1, 0, 2).astype(np.float32)
    bi = (0.5 * (pos + neg)).astype(np.float32)
    return pos, neg, bi


def _worker_extract_per_sc(args):
    idx, path = args
    raw, _ = bac._parse_csv(path)
    arr = raw[:bac.CSI_TIME]
    if len(arr) < bac.CSI_TIME:
        arr = np.vstack([arr, np.zeros((bac.CSI_TIME - len(arr), 104), dtype=np.float32)])
    imag = arr[:, 0::2]
    real = arr[:, 1::2]

    amp = np.sqrt(real ** 2 + imag ** 2)
    mu_a = amp.mean(axis=0, keepdims=True)
    sd_a = amp.std(axis=0, keepdims=True) + 1e-8
    amp_norm = (amp - mu_a) / sd_a
    amp_diff = np.diff(amp_norm, axis=0, prepend=amp_norm[0:1])

    coeffs = pywt.wavedec(amp_norm, "db4", level=3, axis=0)
    dwt_iso = [coeffs[0], np.zeros_like(coeffs[1]), np.zeros_like(coeffs[2]), np.zeros_like(coeffs[3])]
    amp_dwt = pywt.waverec(dwt_iso, "db4", axis=0)[:bac.CSI_TIME]

    raw_phase = np.angle(real + 1j * imag)
    phase_unw = np.unwrap(raw_phase, axis=1)
    k = np.arange(52, dtype=np.float32) - 25.5
    slope = np.sum(k * (phase_unw - phase_unw.mean(axis=1, keepdims=True)), axis=1, keepdims=True) / np.sum(k ** 2)
    phase_san = phase_unw - (slope * k + phase_unw.mean(axis=1, keepdims=True))
    phase_san_diff = np.diff(phase_san, axis=0, prepend=phase_san[0:1])

    amp_phys = amp / np.maximum(mu_a, 1e-3)
    c_san = amp_phys * np.exp(1j * phase_san)
    c_dyn = c_san - c_san.mean(axis=0, keepdims=True)

    c_raw = amp_phys * np.exp(1j * raw_phase)
    conj_raw = c_raw[:, 1:] * np.conj(c_raw[:, :-1])  # (950, 51)
    conj_dyn = conj_raw - conj_raw.mean(axis=0, keepdims=True)

    m0 = _stft_real_per_sc(amp_norm)
    m1 = _stft_real_per_sc(amp_diff)
    m2 = _stft_real_per_sc(amp_dwt)
    m3 = _stft_real_per_sc(phase_san)
    m4 = _stft_real_per_sc(phase_san_diff)
    m5, m6, _ = _stft_complex_per_sc(c_dyn)
    _, _, m7_51 = _stft_complex_per_sc(conj_dyn)
    m7 = m7_51 if m7_51.shape[0] == 52 else np.concatenate([m7_51[0:1], m7_51], axis=0)

    mag_8 = np.stack([m0, m1, m2, m3, m4, m5, m6, m7], axis=1).astype(np.float16)

    # Pre-FFT cheap per-subcarrier descriptors (52, 5)
    amp_raw_diff = np.diff(amp, axis=0, prepend=amp[0:1])
    adj_ph_diff = np.angle(c_raw[:, 1:] * np.conj(c_raw[:, :-1]))
    adj_ph_std_51 = adj_ph_diff.std(axis=0)
    adj_ph_std = np.concatenate([adj_ph_std_51[0:1], adj_ph_std_51]).astype(np.float32)
    p95 = np.percentile(amp, 95, axis=0)
    desc = np.stack([
        mu_a.squeeze(0),
        amp.std(axis=0),
        amp_raw_diff.std(axis=0),
        adj_ph_std,
        p95 / np.maximum(mu_a.squeeze(0), 1e-3),
    ], axis=-1).astype(np.float32)
    return idx, desc, mag_8


def build_or_load_per_sc_cache(data_dir, workers):
    if os.path.exists(SC_MAG_NPY) and os.path.exists(SC_META_NPZ):
        meta = np.load(SC_META_NPZ)
        M_f16 = np.load(SC_MAG_NPY)  # (2240, 52, 8, 33, 28) float16 (~1.72 GB)
        print(f"Loaded per-SC float16 cache: M={M_f16.shape}, desc={meta['desc'].shape}", flush=True)
        return M_f16, meta["desc"], meta["y"], meta["participant"], meta["environment"]

    assert os.path.isdir(data_dir), f"Dataset directory not found: {data_dir}"
    os.makedirs(CACHE_DIR, exist_ok=True)
    samples = bac.discover_csv_samples(data_dir)
    assert len(samples) > 0, f"No ESP-Fi CSV samples found under {data_dir}"
    n = len(samples)
    y = np.array([s["label"] for s in samples], dtype=np.int64)
    part = np.array([s["participant"] for s in samples], dtype=np.int64)
    env = np.array([s["environment"] for s in samples], dtype=np.int64)

    print(f"Extracting per-subcarrier 8-ch STFT cache for {n} trials on {workers} workers...", flush=True)
    t0 = time.time()
    M_f16 = np.empty((n, 52, 8, 33, 28), dtype=np.float16)
    desc = np.empty((n, 52, 5), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        tasks = [(i, s["path"]) for i, s in enumerate(samples)]
        for idx, d_i, m_i in ex.map(_worker_extract_per_sc, tasks, chunksize=16):
            desc[idx] = d_i
            M_f16[idx] = m_i
    np.save(SC_MAG_NPY, M_f16)
    np.savez(SC_META_NPZ, desc=desc, y=y, participant=part, environment=env)
    print(f"Saved {SC_MAG_NPY} in {time.time() - t0:.1f}s ({M_f16.nbytes / 1e6:.1f} MB)", flush=True)
    return M_f16, desc, y, part, env


# ==============================================================================
# Hardware Device Selection & DirectML Safe Op Verification
# ==============================================================================

def _weighted_sc_average(w, mb):
    """DirectML-safe replacement for torch.einsum('bs,bschw->bchw', w, mb)."""
    B = mb.shape[0]
    return torch.bmm(w.unsqueeze(1), mb.reshape(B, 52, -1)).reshape(B, 8, 33, 28)


class SubcarrierSelectorNet(nn.Module):
    """Lightweight pre-FFT subcarrier selector (~1,701 params, 0 FFT needed before selection)."""

    def __init__(self, in_feats=5, hidden=20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_feats, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )

    def forward(self, desc_norm, K, temp=1.0, hard=True):
        logits = self.net(desc_norm.permute(0, 2, 1)).squeeze(1)  # (B, 52)
        probs = torch.softmax(logits / temp, dim=-1)
        topk_idx = torch.topk(logits, k=K, dim=-1).indices
        hard_mask = torch.zeros_like(logits)
        hard_mask.scatter_(1, topk_idx, 1.0 / float(K))
        if hard:
            return hard_mask + (probs - probs.detach()), probs, topk_idx
        return probs, probs, topk_idx


def aggregate_subset_tensor(M_sub_float):
    """Apply exact log1p + per-sample per-channel z-score normalization."""
    x = torch.log1p(torch.clamp(M_sub_float, min=0.0))
    mu = x.mean(dim=(-2, -1), keepdim=True)
    sd = x.std(dim=(-2, -1), unbiased=False, keepdim=True) + 1e-8
    return (x - mu) / sd


def _smoke_test_device(device):
    """Verify 1-batch forward+backward through selector + CSIMultimodalNet succeeds on device."""
    sel = SubcarrierSelectorNet().to(device)
    net = rrb.CSIMultimodalNet(in_channels=8, num_classes=rrb.NUM_CLASSES).to(device)
    mb = torch.rand(2, 52, 8, 33, 28, device=device)
    db = torch.randn(2, 52, 5, device=device)
    yb = torch.tensor([0, 1], dtype=torch.long, device=device)
    w, _, _ = sel(db, K=4, temp=1.0, hard=True)
    x = aggregate_subset_tensor(_weighted_sc_average(w, mb))
    loss = nn.CrossEntropyLoss()(net(x), yb)
    loss.backward()


def select_device(requested):
    candidates = []
    if requested == "cuda":
        candidates.append(("cuda", lambda: torch.device("cuda")))
    elif requested == "dml":
        candidates.append(("dml", None))
    elif requested == "cpu":
        return torch.device("cpu"), "cpu"
    else:  # auto
        if torch.cuda.is_available():
            candidates.append(("cuda", lambda: torch.device("cuda")))
        candidates.append(("dml", None))

    for name, fn in candidates:
        try:
            if name == "dml":
                import torch_directml  # type: ignore
                dev = torch_directml.device()
                dev_label = f"directml ({torch_directml.device_name(0)})"
            else:
                dev = fn()
                dev_label = f"cuda ({torch.cuda.get_device_name(0)})"
            _smoke_test_device(dev)
            print(f"[Device] Using {dev_label} (forward+backward smoke test passed).", flush=True)
            return dev, dev_label
        except ImportError:
            if requested == "dml":
                print("[Device] torch-directml not installed; falling back to CPU.", flush=True)
        except Exception as exc:
            print(f"[Device] {name} smoke test failed ({exc}); falling back...", flush=True)

    print("[Device] Using CPU.", flush=True)
    return torch.device("cpu"), "cpu"


# ==============================================================================
# Subset Feature Computation & Evaluators
# ==============================================================================

def compute_subset_features(M_f16, desc, idx, K, mode, chunk_size=256):
    """Select K subcarriers for indices `idx` and return normalized float32 tensor (len(idx), 8, 33, 28)."""
    N = len(idx)
    out = np.empty((N, 8, 33, 28), dtype=np.float32)
    cols_u = np.array([26], dtype=np.int64) if K == 1 else np.round(np.linspace(0, 51, K)).astype(np.int64)

    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        b_idx = idx[s0:s1]
        nb = len(b_idx)
        if mode == "Full52":
            M_sub = M_f16[b_idx].mean(axis=1, dtype=np.float32)
        elif mode == "UniformK":
            M_sub = M_f16[b_idx][:, cols_u].mean(axis=1, dtype=np.float32)
        elif mode == "VarTopK":
            sc_std = desc[b_idx, :, 1]
            top_idx = np.argsort(-sc_std, axis=1)[:, :K]
            M_sel = np.empty((nb, K, 8, 33, 28), dtype=np.float32)
            for i in range(nb):
                M_sel[i] = M_f16[b_idx[i], top_idx[i]].astype(np.float32)
            M_sub = M_sel.mean(axis=1)
        else:
            raise ValueError(mode)
        out[s0:s1] = aggregate_subset_tensor(torch.from_numpy(M_sub)).numpy().astype(np.float32)
    return out


def eval_model_on_tensors(model, X_te, y_te, device, batch_size=64):
    model.eval()
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X_te)), torch.from_numpy(y_te))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    yp = []
    with torch.no_grad():
        for xb, _ in loader:
            logits = model(xb.to(device))
            yp.extend(logits.argmax(1).cpu().numpy())
    yp = np.asarray(yp, dtype=np.int64)
    return {
        "acc": float(accuracy_score(y_te, yp)),
        "f1": float(f1_score(y_te, yp, average="macro", zero_division=0)),
        "fall_recall": float(recall_score(y_te, yp, labels=[1], average=None, zero_division=0)[0]),
    }


def _train_selector_core(backbone, M_f16, desc, y, tr_idx, iv_idx, te_idx, K, seed,
                         device, epochs, joint=False):
    """Train either plug-and-play selector (frozen backbone) or joint selector+backbone."""
    rrb.set_seed(seed)
    if joint:
        backbone = rrb.CSIMultimodalNet(in_channels=8, num_classes=rrb.NUM_CLASSES).to(device)
    else:
        backbone = backbone.to(device)
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

    d_mu = desc[tr_idx].mean(axis=(0, 1), keepdims=True)
    d_sd = desc[tr_idx].std(axis=(0, 1), keepdims=True) + 1e-6
    desc_norm = ((desc - d_mu) / d_sd).astype(np.float32)

    selector = SubcarrierSelectorNet(in_feats=5, hidden=20).to(device)
    M_tr = torch.from_numpy(M_f16[tr_idx])
    d_tr = torch.from_numpy(desc_norm[tr_idx])
    y_tr_t = torch.from_numpy(y[tr_idx])
    M_iv = torch.from_numpy(M_f16[iv_idx])
    d_iv = torch.from_numpy(desc_norm[iv_idx])
    y_iv_np = y[iv_idx]
    M_te = torch.from_numpy(M_f16[te_idx])
    d_te = torch.from_numpy(desc_norm[te_idx])
    y_te_np = y[te_idx]

    g = torch.Generator()
    g.manual_seed(seed)
    bs = rrb.BATCH_SIZE if joint else 128

    if joint:
        criterion = nn.CrossEntropyLoss(label_smoothing=rrb.LABEL_SMOOTHING)
        optimizer = optim.AdamW([
            {"params": selector.parameters(), "lr": 2.5e-3, "weight_decay": 1e-4},
            {"params": backbone.parameters(), "lr": rrb.LR, "weight_decay": rrb.WEIGHT_DECAY},
        ])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = optim.AdamW(selector.parameters(), lr=8e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-4)

    best_iv_f1 = -1.0
    best_sel = {k: v.detach().cpu().clone() for k, v in selector.state_dict().items()}
    best_bb = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()} if joint else None
    no_imp = 0

    for ep in range(1, epochs + 1):
        temp = max(0.35, 1.5 * (0.94 ** (ep - 1))) if joint else max(0.35, 1.2 * (0.86 ** (ep - 1)))
        selector.train()
        if joint:
            backbone.train()
        perm = torch.randperm(len(tr_idx), generator=g)
        for start in range(0, len(tr_idx), bs):
            bidx = perm[start:start + bs]
            mb = M_tr[bidx].to(device).float()
            db = d_tr[bidx].to(device)
            yb = y_tr_t[bidx].to(device)
            optimizer.zero_grad()
            w, probs, _ = selector(db, K, temp=temp, hard=True)
            x = aggregate_subset_tensor(_weighted_sc_average(w, mb))
            if joint:
                x = rrb.augment_batch(x.cpu()).to(device)
            logits = backbone(x)
            loss_ce = criterion(logits, yb)
            mean_p = probs.mean(dim=0)
            div_coef = 0.05 if joint else 0.03
            loss_div = div_coef * torch.sum(mean_p * torch.log(mean_p * 52.0 + 1e-8))
            (loss_ce + loss_div).backward()
            params = list(selector.parameters()) + (list(backbone.parameters()) if joint else [])
            nn.utils.clip_grad_norm_(params, 3.0 if joint else 2.0)
            optimizer.step()
        scheduler.step()

        selector.eval()
        if joint:
            backbone.eval()
        yp = []
        with torch.no_grad():
            for start in range(0, len(iv_idx), bs):
                w, _, _ = selector(d_iv[start:start + bs].to(device), K, temp=0.35, hard=True)
                x = aggregate_subset_tensor(_weighted_sc_average(w, M_iv[start:start + bs].to(device).float()))
                yp.extend(backbone(x).argmax(1).cpu().numpy())
        iv_f1 = f1_score(y_iv_np, yp, average="macro", zero_division=0)
        if iv_f1 > best_iv_f1:
            best_iv_f1 = iv_f1
            best_sel = {k: v.detach().cpu().clone() for k, v in selector.state_dict().items()}
            if joint:
                best_bb = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if joint and no_imp >= rrb.PATIENCE:
                break

    selector.load_state_dict(best_sel)
    selector.eval()
    if joint:
        backbone.load_state_dict(best_bb)
        backbone.eval()

    yp, chosen_list = [], []
    with torch.no_grad():
        for start in range(0, len(te_idx), bs):
            w, _, topk_idx = selector(d_te[start:start + bs].to(device), K, temp=0.35, hard=True)
            x = aggregate_subset_tensor(_weighted_sc_average(w, M_te[start:start + bs].to(device).float()))
            yp.extend(backbone(x).argmax(1).cpu().numpy())
            chosen_list.append(topk_idx.cpu().numpy())

    yt = np.asarray(y_te_np, dtype=np.int64)
    yp = np.asarray(yp, dtype=np.int64)
    chosen = np.concatenate(chosen_list, axis=0)
    return {
        "acc": float(accuracy_score(yt, yp)),
        "f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "fall_recall": float(recall_score(yt, yp, labels=[1], average=None, zero_division=0)[0]),
        "unique_selected_subcarriers": int(len(np.unique(chosen))),
        "selector_params": int(sum(p.numel() for p in selector.parameters())),
        "y_true": yt,
        "y_pred": yp,
    }


def summarize_5seed(runs, ref_52_accs):
    accs = [r["acc"] * 100.0 for r in runs]
    f1s = [r["f1"] * 100.0 for r in runs]
    frs = [r["fall_recall"] * 100.0 for r in runs]
    _, p_vs_52 = stats.ttest_rel(accs, ref_52_accs)
    return {
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs, ddof=1)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s, ddof=1)),
        "fall_recall_mean": float(np.mean(frs)),
        "paired_t_p_vs_k52": float(p_vs_52),
        "per_seed": [
            {"seed": s, "acc": round(a, 4), "f1": round(f, 4), "fall_recall": round(fr, 4)}
            for s, a, f, fr in zip(SEEDS, accs, f1s, frs)
        ],
    }


def _save_json(results):
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Subcarrier Pareto & Learned Selector Benchmarks")
    parser.add_argument("--data-dir", default=os.path.join(".", "ESP-Fi_dataset"), help="Path to ESP-Fi_dataset")
    parser.add_argument("--device", default="auto", choices=["auto", "dml", "cuda", "cpu"], help="Compute device")
    parser.add_argument("--mode", default="both", choices=["plug_and_play", "full_retrain", "both"], help="Experiment mode")
    parser.add_argument("--epochs-selector", type=int, default=12, help="Epochs for plug-and-play selector")
    parser.add_argument("--epochs-full", type=int, default=35, help="Epochs for from-scratch full_retrain")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1), help="CPU workers for cache extraction")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device, device_label = select_device(args.device)
    M_f16, desc, y, part, env = build_or_load_per_sc_cache(args.data_dir, args.workers)
    idx_all = np.arange(len(y))

    # Build exact 5 audited splits & load checkpoints when needed
    splits = {}
    backbones = {}
    k52_runs = []
    for seed in SEEDS:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=seed + 1000, stratify=y[trval_idx])
        splits[seed] = (tr_idx, iv_idx, te_idx)

        ckpt_path = os.path.join(OUT_DIR, f"best_audited_seed{seed}.pth")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            assert np.array_equal(np.asarray(ckpt["test_idx"]), te_idx), f"Mismatch test_idx on seed {seed}"
            model = rrb.CSIMultimodalNet(in_channels=8, num_classes=rrb.NUM_CLASSES).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            backbones[seed] = model

            X52_te = compute_subset_features(M_f16, desc, te_idx, 52, "Full52")
            r52 = eval_model_on_tensors(model, X52_te, y[te_idx], device)
            ckpt_acc = float(ckpt.get("test_acc", ckpt.get("acc"))) * 100.0
            print(f"[Verify K=52 seed={seed}] ckpt={ckpt_acc:.2f}% | cache_reconstructed={r52['acc']*100:.2f}% | FR={r52['fall_recall']*100:.2f}%", flush=True)
            k52_runs.append(r52)

    if len(k52_runs) == len(SEEDS):
        ref_52_accs = [r["acc"] * 100.0 for r in k52_runs]
        k52_summary = {
            "acc_mean": float(np.mean(ref_52_accs)),
            "acc_std": float(np.std(ref_52_accs, ddof=1)),
            "f1_mean": float(np.mean([r["f1"] * 100.0 for r in k52_runs])),
            "fall_recall_mean": float(np.mean([r["fall_recall"] * 100.0 for r in k52_runs])),
            "per_seed_acc": [round(x, 4) for x in ref_52_accs],
        }
    else:
        with open(os.path.join(OUT_DIR, "stage1_baselines.json")) as f:
            s1 = json.load(f)
        ref_52_accs = [r["acc"] * 100.0 for r in s1["Multimodal_8ch"]["runs"]]
        k52_summary = {
            "acc_mean": float(np.mean(ref_52_accs)),
            "acc_std": float(np.std(ref_52_accs, ddof=1)),
            "per_seed_acc": [round(x, 4) for x in ref_52_accs],
        }

    results = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)
    results["protocol"] = "Exact run_rigorous_benchmarks.py 5-seed splits (train=1792, inner_val=224, test=224)"
    results["device"] = device_label
    results["k52_verified"] = k52_summary

    t0 = time.time()

    # 1. Plug-and-play (frozen audited backbones)
    if args.mode in ("plug_and_play", "both"):
        assert len(backbones) == len(SEEDS), "Missing best_audited_seed*.pth checkpoints for plug_and_play mode!"
        print("\n=== MODE 1: Plug-and-Play (Frozen Audited Backbones) ===", flush=True)
        results.setdefault("pareto_5seed", {})
        for K in KS:
            results["pareto_5seed"][str(K)] = {}
            raw_runs = {}
            for method in ["UniformK", "VarTopK", "LearnedGateK"]:
                tm = time.time()
                runs = []
                for seed in SEEDS:
                    tr_idx, iv_idx, te_idx = splits[seed]
                    model = backbones[seed]
                    if method == "LearnedGateK":
                        r = _train_selector_core(
                            model, M_f16, desc, y, tr_idx, iv_idx, te_idx, K, seed,
                            device=device, epochs=args.epochs_selector, joint=False,
                        )
                    else:
                        X_te = compute_subset_features(M_f16, desc, te_idx, K, method)
                        r = eval_model_on_tensors(model, X_te, y[te_idx], device)
                    runs.append(r)
                raw_runs[method] = runs
                summ = summarize_5seed(runs, ref_52_accs)
                summ["dsp_batch_est_ms"] = round(695.85 * (float(K) / 52.0), 2)
                summ["dsp_ring_hop32_est_ms"] = round(76.92 * (float(K) / 52.0), 2)
                if method == "LearnedGateK":
                    summ["selector_params"] = runs[0]["selector_params"]
                    summ["mean_unique_scs"] = float(np.mean([r["unique_selected_subcarriers"] for r in runs]))
                results["pareto_5seed"][str(K)][method] = summ
                print(
                    f"[Plug K={K:2d} {method:<12s}] Acc={summ['acc_mean']:.2f}%±{summ['acc_std']:.2f}% | "
                    f"F1={summ['f1_mean']:.2f}% | FR={summ['fall_recall_mean']:.2f}% | "
                    f"p_vs_52={summ['paired_t_p_vs_k52']:.4f} ({time.time() - tm:.1f}s)",
                    flush=True,
                )

            accs_l = [r["acc"] * 100.0 for r in raw_runs["LearnedGateK"]]
            accs_v = [r["acc"] * 100.0 for r in raw_runs["VarTopK"]]
            accs_u = [r["acc"] * 100.0 for r in raw_runs["UniformK"]]
            _, p_lv = stats.ttest_rel(accs_l, accs_v)
            _, p_lu = stats.ttest_rel(accs_l, accs_u)
            results["pareto_5seed"][str(K)]["paired_comparisons"] = {
                "learned_minus_var_pp": float(np.mean(accs_l) - np.mean(accs_v)),
                "learned_vs_var_p": float(p_lv),
                "learned_minus_uniform_pp": float(np.mean(accs_l) - np.mean(accs_u)),
                "learned_vs_uniform_p": float(p_lu),
            }
            results["runtime_sec"] = round(time.time() - t0, 1)
            _save_json(results)

    # 2. Full From-Scratch Retrain (5-seed + 4-fold LORO)
    if args.mode in ("full_retrain", "both"):
        print("\n=== MODE 2: Full From-Scratch Retrain (5-Seed Pareto + LORO) ===", flush=True)
        results.setdefault("full_retrain_5seed", {})
        for K in KS:
            results["full_retrain_5seed"][str(K)] = {}
            raw_runs = {}
            for method in ["UniformK", "VarTopK", "LearnedGateK"]:
                tm = time.time()
                runs = []
                if method in ("UniformK", "VarTopK"):
                    X_sub = compute_subset_features(M_f16, desc, idx_all, K, method)
                for seed in SEEDS:
                    tr_idx, iv_idx, te_idx = splits[seed]
                    if method == "LearnedGateK":
                        r = _train_selector_core(
                            None, M_f16, desc, y, tr_idx, iv_idx, te_idx, K, seed,
                            device=device, epochs=args.epochs_full, joint=True,
                        )
                    else:
                        res = rrb.train_leakage_free(
                            X_sub[tr_idx], y[tr_idx], X_sub[iv_idx], y[iv_idx], X_sub[te_idx], y[te_idx],
                            arch_name="multimodal", seed=seed, epochs=args.epochs_full,
                            device=device, verbose=False,
                        )
                        fr = float(recall_score(res["y_true"], res["y_pred"], labels=[1], average=None, zero_division=0)[0])
                        r = {"acc": float(res["acc"]), "f1": float(res["f1"]), "fall_recall": fr}
                    runs.append(r)
                raw_runs[method] = runs
                summ = summarize_5seed(runs, ref_52_accs)
                summ["dsp_batch_est_ms"] = round(695.85 * (float(K) / 52.0), 2)
                summ["dsp_ring_hop32_est_ms"] = round(76.92 * (float(K) / 52.0), 2)
                if method == "LearnedGateK":
                    summ["selector_params"] = runs[0]["selector_params"]
                    summ["mean_unique_scs"] = float(np.mean([r["unique_selected_subcarriers"] for r in runs]))
                results["full_retrain_5seed"][str(K)][method] = summ
                print(
                    f"[Full K={K:2d} {method:<12s}] Acc={summ['acc_mean']:.2f}%±{summ['acc_std']:.2f}% | "
                    f"F1={summ['f1_mean']:.2f}% | FR={summ['fall_recall_mean']:.2f}% | "
                    f"p_vs_52={summ['paired_t_p_vs_k52']:.4f} ({time.time() - tm:.1f}s)",
                    flush=True,
                )

            accs_l = [r["acc"] * 100.0 for r in raw_runs["LearnedGateK"]]
            accs_v = [r["acc"] * 100.0 for r in raw_runs["VarTopK"]]
            accs_u = [r["acc"] * 100.0 for r in raw_runs["UniformK"]]
            _, p_lv = stats.ttest_rel(accs_l, accs_v)
            _, p_lu = stats.ttest_rel(accs_l, accs_u)
            results["full_retrain_5seed"][str(K)]["paired_comparisons"] = {
                "learned_minus_var_pp": float(np.mean(accs_l) - np.mean(accs_v)),
                "learned_vs_var_p": float(p_lv),
                "learned_minus_uniform_pp": float(np.mean(accs_l) - np.mean(accs_u)),
                "learned_vs_uniform_p": float(p_lu),
            }
            results["runtime_sec"] = round(time.time() - t0, 1)
            _save_json(results)

        # 4-Fold LORO for K in {4, 8, 16} (seed 666)
        results.setdefault("loro_k_sweep", {})
        unique_envs = sorted(np.unique(env).tolist())
        for K in LORO_KS:
            results["loro_k_sweep"][str(K)] = {}
            for method in ["UniformK", "VarTopK", "LearnedGateK"]:
                fold_accs, yt_all, yp_all = [], [], []
                if method in ("UniformK", "VarTopK"):
                    X_sub = compute_subset_features(M_f16, desc, idx_all, K, method)
                for e in unique_envs:
                    te_idx = np.where(env == e)[0]
                    tr_full = np.where(env != e)[0]
                    tr_idx, iv_idx = train_test_split(tr_full, test_size=0.15, stratify=y[tr_full], random_state=666 + int(e))
                    if method == "LearnedGateK":
                        r = _train_selector_core(
                            None, M_f16, desc, y, tr_idx, iv_idx, te_idx, K, 666,
                            device=device, epochs=args.epochs_full, joint=True,
                        )
                    else:
                        res = rrb.train_leakage_free(
                            X_sub[tr_idx], y[tr_idx], X_sub[iv_idx], y[iv_idx], X_sub[te_idx], y[te_idx],
                            arch_name="multimodal", seed=666, epochs=args.epochs_full,
                            device=device, verbose=False,
                        )
                        r = {"acc": res["acc"], "y_true": res["y_true"], "y_pred": res["y_pred"]}
                    fold_accs.append(r["acc"] * 100.0)
                    yt_all.append(r["y_true"])
                    yp_all.append(r["y_pred"])
                yt_p = np.concatenate(yt_all)
                yp_p = np.concatenate(yp_all)
                pooled_acc = float(accuracy_score(yt_p, yp_p) * 100.0)
                pooled_f1 = float(f1_score(yt_p, yp_p, average="macro", zero_division=0) * 100.0)
                results["loro_k_sweep"][str(K)][method] = {
                    "pooled_acc": pooled_acc,
                    "pooled_f1": pooled_f1,
                    "per_room_acc": [round(float(x), 2) for x in fold_accs],
                }
                print(f"[LORO K={K:2d} {method:<12s}] Pooled={pooled_acc:.2f}% | Rooms={[round(x, 1) for x in fold_accs]}", flush=True)
            results["runtime_sec"] = round(time.time() - t0, 1)
            _save_json(results)

    results["runtime_sec"] = round(time.time() - t0, 1)
    _save_json(results)
    print(f"\nSaved verified subcarrier Pareto & learned selector ledger to {OUT_JSON} in {results['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
