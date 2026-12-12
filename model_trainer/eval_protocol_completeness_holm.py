#!/usr/bin/env python3
"""
Tier 1.2: Protocol Completeness & Holm-Bonferroni Multiple-Comparison Control.
1. Adds ESPFiCNN (28.4K) to LOSO and LORO paired tests against MatchedAmp157k & Multimodal8ch.
2. Trains & evaluates two published Wi-Fi CSI HAR baselines under the EXACT identical
   leakage-free protocol (5-seed, 8-fold LOSO, 4-fold LORO):
   - Published_CNN_BiLSTM_Amp (2D CNN + 2-layer BiLSTM on Amp spectrograms, ~148K params)
   - Published_DenseNet1D_LSTM_Amp (Compact DenseNet1D + LSTM inspired by Armenta-Garcia Sensors 2025, ~122K params)
3. Computes exact McNemar & paired-t tests with Holm-Bonferroni step-down adjusted p-values.
"""

import os
import json
import time
import numpy as np
from scipy import stats
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

import run_rigorous_benchmarks as rrb
from run_rigorous_benchmarks import (
    MAIN_CACHE, OUT_DIR, SEEDS, EPOCHS, PATIENCE, NUM_CLASSES,
    summarize_predictions, paired_tests, _fold_cache_path, _load_cached_fold, _save_cached_fold
)

OUT_JSON = os.path.join(OUT_DIR, "t1_protocol_completeness_holm.json")


class PublishedCNNBiLSTM(nn.Module):
    """Canonical Wi-Fi CSI spectrogram CNN + 2-layer BiLSTM baseline (~148K params)."""
    def __init__(self, in_channels=3, num_classes=7):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # 33 -> 16
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # 16 -> 8
            nn.Conv2d(48, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),  # (B, 64, 1, T)
        )
        self.lstm = nn.LSTM(64, 40, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(80, num_classes),
        )

    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)  # (B, T, 64)
        out, _ = self.lstm(f)
        return self.head(out.mean(dim=1))


class _DenseLayer1D(nn.Module):
    def __init__(self, in_c, growth=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_c), nn.ReLU(inplace=True),
            nn.Conv1d(in_c, growth * 2, 1, bias=False),
            nn.BatchNorm1d(growth * 2), nn.ReLU(inplace=True),
            nn.Conv1d(growth * 2, growth, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat([x, self.net(x)], dim=1)


class _DenseBlock1D(nn.Module):
    def __init__(self, in_c, n_layers, growth=16):
        super().__init__()
        layers = []
        c = in_c
        for _ in range(n_layers):
            layers.append(_DenseLayer1D(c, growth))
            c += growth
        self.block = nn.Sequential(*layers)
        self.out_c = c

    def forward(self, x):
        return self.block(x)


class PublishedDenseNet1DLSTM(nn.Module):
    """Compact 1D DenseNet + LSTM baseline inspired by Armenta-Garcia et al. (Sensors 2025, ~122K params)."""
    def __init__(self, in_channels=3, num_classes=7):
        super().__init__()
        # Flatten (C, F) -> C*F channels over T=28 time steps
        self.in_conv = nn.Sequential(
            nn.Conv1d(in_channels * 33, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
        )
        self.db1 = _DenseBlock1D(32, n_layers=3, growth=14)
        self.tr1 = nn.Sequential(
            nn.BatchNorm1d(self.db1.out_c), nn.ReLU(inplace=True),
            nn.Conv1d(self.db1.out_c, 40, 1, bias=False),
            nn.AvgPool1d(2, stride=2),
        )
        self.db2 = _DenseBlock1D(40, n_layers=4, growth=14)
        self.tr2 = nn.Sequential(
            nn.BatchNorm1d(self.db2.out_c), nn.ReLU(inplace=True),
            nn.Conv1d(self.db2.out_c, 48, 1, bias=False),
            nn.AvgPool1d(2, stride=2),
        )
        self.lstm = nn.LSTM(48, 48, num_layers=1, batch_first=True, bidirectional=False)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(48, num_classes),
        )

    def forward(self, x):
        B, C, F, T = x.shape
        x = x.reshape(B, C * F, T)
        x = self.in_conv(x)
        x = self.tr1(self.db1(x))
        x = self.tr2(self.db2(x))
        seq = x.permute(0, 2, 1)  # (B, T', 48)
        out, _ = self.lstm(seq)
        return self.head(out.mean(dim=1))


# Register new architectures into rrb.build_model dynamically
_orig_build_model = rrb.build_model


def _extended_build_model(arch_name, in_channels):
    if arch_name == "pub_cnn_bilstm":
        return PublishedCNNBiLSTM(in_channels=in_channels, num_classes=NUM_CLASSES)
    elif arch_name == "pub_densenet1d_lstm":
        return PublishedDenseNet1DLSTM(in_channels=in_channels, num_classes=NUM_CLASSES)
    return _orig_build_model(arch_name, in_channels)


rrb.build_model = _extended_build_model


def holm_adjust(p_vals):
    """Holm-Bonferroni step-down adjustment for a list of p-values."""
    m = len(p_vals)
    if m == 0:
        return []
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_vals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def load_stage1_runs_grouped(key_prefix, n_groups):
    p = np.load(os.path.join(OUT_DIR, "stage1_preds.npz"))
    yt, yp = p[f"{key_prefix}_yt"], p[f"{key_prefix}_yp"]
    n = len(yt) // n_groups
    runs = []
    for i in range(n_groups):
        s_yt, s_yp = yt[i * n:(i + 1) * n], yp[i * n:(i + 1) * n]
        runs.append({
            "acc": float(accuracy_score(s_yt, s_yp)),
            "f1": float(f1_score(s_yt, s_yp, average="macro", zero_division=0)),
            "y_true": s_yt, "y_pred": s_yp,
        })
    return runs


def load_cached_loso_loro(tag, unit_ids):
    runs = []
    for uid in unit_ids:
        cpath = _fold_cache_path(tag, uid)
        d = np.load(cpath)
        runs.append({
            "acc": float(d["acc"]), "f1": float(d["f1"]),
            "params": int(d["params"]), "y_true": d["y_true"], "y_pred": d["y_pred"],
        })
    return runs


def apply_holm_to_family(tests_list):
    pm = holm_adjust([t["mcnemar_p"] for t in tests_list])
    pt = holm_adjust([t["paired_t_p"] for t in tests_list])
    for t, hm, ht in zip(tests_list, pm, pt):
        t["mcnemar_p_holm"] = hm
        t["paired_t_p_holm"] = ht
    return tests_list


def main():
    t0 = time.time()
    d = np.load(MAIN_CACHE)
    X11, y, participant, environment = d["X"], d["y"], d["participant"], d["environment"]
    X_amp = X11[:, [0, 1, 2]]

    for aname in ["pub_cnn_bilstm", "pub_densenet1d_lstm"]:
        m = rrb.build_model(aname, 3)
        print(f"Model {aname}: {sum(p.numel() for p in m.parameters()):,} params", flush=True)

    out = {"summaries": {}, "paired_tests_holm": {"5seed": [], "loso": [], "loro": []}}

    # Run both published baselines across 5-seed, LOSO, LORO (uses fold_cache automatically)
    for arch, prefix in [("pub_cnn_bilstm", "Pub_CNN_BiLSTM_Amp"), ("pub_densenet1d_lstm", "Pub_DenseNet1D_LSTM_Amp")]:
        r5, s5 = rrb.run_5seed_experiment(X_amp, y, arch, f"{prefix}_5Seed")
        out["summaries"][f"{prefix}_5Seed"] = s5
        rrb._json_save(OUT_JSON, out)

        rloso, sloso = rrb.run_loso_experiment(X_amp, y, participant, arch, f"{prefix}_LOSO")
        out["summaries"][f"{prefix}_LOSO"] = sloso
        rrb._json_save(OUT_JSON, out)

        rloro, sloro = rrb.run_loro_experiment(X_amp, y, environment, arch, f"{prefix}_LORO")
        out["summaries"][f"{prefix}_LORO"] = sloro
        rrb._json_save(OUT_JSON, out)

    # Load all existing + new runs for unified paired testing with Holm correction
    runs_5 = {
        "ESPFiCNN_28k": load_stage1_runs_grouped("cnn_5", 5),
        "MatchedAmp_157k": load_stage1_runs_grouped("match_5", 5),
        "Multimodal_8ch": load_stage1_runs_grouped("mm_5", 5),
        "Pub_CNN_BiLSTM_Amp": [np.load(_fold_cache_path("Pub_CNN_BiLSTM_Amp_5Seed", f"seed{s}")) for s in SEEDS],
        "Pub_DenseNet1D_LSTM_Amp": [np.load(_fold_cache_path("Pub_DenseNet1D_LSTM_Amp_5Seed", f"seed{s}")) for s in SEEDS],
    }
    for k in ["Pub_CNN_BiLSTM_Amp", "Pub_DenseNet1D_LSTM_Amp"]:
        runs_5[k] = [{"acc": float(r["acc"]), "f1": float(r["f1"]), "y_true": r["y_true"], "y_pred": r["y_pred"]} for r in runs_5[k]]

    p_ids = [f"P{i}" for i in range(1, 9)]
    r_ids = [f"R{i}" for i in range(1, 5)]
    runs_loso = {
        "ESPFiCNN_28k": load_stage1_runs_grouped("cnn_loso", 8),
        "MatchedAmp_157k": load_cached_loso_loro("MatchedAmp157k_LOSO", p_ids),
        "Multimodal_8ch": load_cached_loso_loro("Multimodal8ch_LOSO", p_ids),
        "Pub_CNN_BiLSTM_Amp": load_cached_loso_loro("Pub_CNN_BiLSTM_Amp_LOSO", p_ids),
        "Pub_DenseNet1D_LSTM_Amp": load_cached_loso_loro("Pub_DenseNet1D_LSTM_Amp_LOSO", p_ids),
    }
    runs_loro = {
        "ESPFiCNN_28k": load_stage1_runs_grouped("cnn_loro", 4),
        "MatchedAmp_157k": load_cached_loso_loro("MatchedAmp157k_LORO", r_ids),
        "Multimodal_8ch": load_cached_loso_loro("Multimodal8ch_LORO", r_ids),
        "Pub_CNN_BiLSTM_Amp": load_cached_loso_loro("Pub_CNN_BiLSTM_Amp_LORO", r_ids),
        "Pub_DenseNet1D_LSTM_Amp": load_cached_loso_loro("Pub_DenseNet1D_LSTM_Amp_LORO", r_ids),
    }

    baselines = ["ESPFiCNN_28k", "MatchedAmp_157k", "Pub_CNN_BiLSTM_Amp", "Pub_DenseNet1D_LSTM_Amp"]
    for fam_name, rdict in [("5seed", runs_5), ("loso", runs_loso), ("loro", runs_loro)]:
        print(f"\n=== Paired Tests + Holm-Bonferroni ({fam_name.upper()}) ===", flush=True)
        tests = []
        for b in baselines:
            tests.append(paired_tests(rdict[b], rdict["Multimodal_8ch"], b, "Multimodal_8ch"))
        # Also ESPFiCNN_28k vs MatchedAmp_157k
        tests.append(paired_tests(rdict["ESPFiCNN_28k"], rdict["MatchedAmp_157k"], "ESPFiCNN_28k", "MatchedAmp_157k"))
        apply_holm_to_family(tests)
        out["paired_tests_holm"][fam_name] = tests
        for t in tests:
            print(f"  [HOLM {fam_name}] {t['comparison']}: diff={t['mean_acc_diff']*100:+.2f}%, McNemar p={t['mcnemar_p']:.3e} (p_holm={t['mcnemar_p_holm']:.3e}), t-p={t['paired_t_p']:.3e} (p_holm={t['paired_t_p_holm']:.3e})", flush=True)

    rrb._json_save(OUT_JSON, out)
    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
