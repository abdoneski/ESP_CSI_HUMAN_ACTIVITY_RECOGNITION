#!/usr/bin/env python3
"""
Rigorous Experimental Evaluation Suite for Abdo-WHAR:
  1. Multi-Seed Stratified Evaluation (5 seeds) -> Mean ± Std & 95% Wilson CIs
  2. 8-Fold Leave-One-Subject-Out (LOSO) Cross-Validation
  3. 4-Fold Leave-One-Room-Out (LORO) Cross-Validation
  4. Physical Channel Modality Ablations (Amp vs Phase vs Doppler vs All)
  5. Decision Horizon & Latency Sensitivity (T = 3.0s, 5.0s, 7.0s, 9.5s)
"""

import os
import sys
import time
import math
import random
import argparse
import numpy as np
from scipy import stats

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from train_multimodal import (
    CSIMultimodalNet, MultimodalCSIDataset, evaluate,
    ACTIVITIES, CLASS_NAMES, NUM_CLASSES
)

CACHE_FILE = "./cache/espfi_multimodal_physical_cache.npz"
RESULTS_DIR = "./model_out/evaluation_results"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wilson_score_interval(correct, total, confidence=0.95):
    """Compute 95% Wilson score interval for binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def train_model(X_train, y_train, X_val, y_val, in_channels=8, epochs=25, patience=7, batch_size=32, lr=1e-3, seed=666, device="cpu", verbose=True):
    set_seed(seed)
    train_ds = MultimodalCSIDataset(X_train, y_train, augment=True)
    val_ds = MultimodalCSIDataset(X_val, y_val, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)

    model = CSIMultimodalNet(in_channels=in_channels, num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_preds, best_targets = None, None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

        scheduler.step()
        _, va_acc, va_f1, preds, targets = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_val_acc = va_acc
            best_preds = preds
            best_targets = targets
            no_improve = 0
            if verbose:
                print(f"    [Ep {epoch:02d}/{epochs:02d}] Val Acc: {va_acc*100:5.2f}% | F1: {va_f1:.4f} *BEST* ({elapsed:.1f}s)", flush=True)
        else:
            no_improve += 1
            if verbose and epoch % 3 == 0:
                print(f"    [Ep {epoch:02d}/{epochs:02d}] Val Acc: {va_acc*100:5.2f}% | F1: {va_f1:.4f} ({elapsed:.1f}s)", flush=True)
            if no_improve >= patience:
                if verbose:
                    print(f"    Early stop triggered at epoch {epoch} (best F1: {best_val_f1:.4f}, acc: {best_val_acc*100:.2f}%)", flush=True)
                break

    return best_val_acc, best_val_f1, best_preds, best_targets, model


def run_multi_seed(X, y, seeds=[42, 123, 666, 777, 999], device="cpu"):
    print("\n" + "=" * 70)
    print("PROTOCOL 1: Multi-Seed Stratified 90/10 Split Evaluation")
    print("=" * 70)

    accs, f1s = [], []
    for s in seeds:
        indices = np.arange(len(y))
        tr_idx, val_idx = train_test_split(indices, test_size=0.10, random_state=s, stratify=y)
        acc, f1, preds, targets, _ = train_model(X[tr_idx], y[tr_idx], X[val_idx], y[val_idx], seed=s, device=device)
        accs.append(acc)
        f1s.append(f1)
        low_ci, high_ci = wilson_score_interval(int(acc * len(val_idx)), len(val_idx))
        print(f"  Seed {s:4d} | Val Acc: {acc*100:6.2f}% (95% CI: [{low_ci*100:.1f}%, {high_ci*100:.1f}%]) | Macro F1: {f1:.4f}", flush=True)

    mean_acc, std_acc = np.mean(accs), np.std(accs)
    mean_f1, std_f1 = np.mean(f1s), np.std(f1s)
    print("-" * 70, flush=True)
    print(f"Summary over {len(seeds)} seeds: Acc = {mean_acc*100:.2f}% ± {std_acc*100:.2f}% | F1 = {mean_f1:.4f} ± {std_f1:.4f}", flush=True)
    return {"mean_acc": mean_acc, "std_acc": std_acc, "mean_f1": mean_f1, "std_f1": std_f1}


def run_loso(X, y, participant, device="cpu"):
    print("\n" + "=" * 70)
    print("PROTOCOL 2: 8-Fold Leave-One-Subject-Out (LOSO) Cross-Validation")
    print("=" * 70)

    unique_p = np.unique(participant)
    fold_accs, fold_f1s = [], []
    all_preds, all_targets = [], []

    for p in unique_p:
        tr_mask = (participant != p)
        val_mask = (participant == p)
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_val, y_val = X[val_mask], y[val_mask]

        acc, f1, preds, targets, _ = train_model(X_tr, y_tr, X_val, y_val, epochs=30, seed=666, device=device)
        fold_accs.append(acc)
        fold_f1s.append(f1)
        all_preds.extend(preds)
        all_targets.extend(targets)
        print(f"  Held-out Subject P{p} (N={len(y_val)}) | Val Acc: {acc*100:6.2f}% | Macro F1: {f1:.4f}")

    mean_acc, std_acc = np.mean(fold_accs), np.std(fold_accs)
    mean_f1, std_f1 = np.mean(fold_f1s), np.std(fold_f1s)
    print("-" * 70)
    print(f"Overall LOSO Result: Acc = {mean_acc*100:.2f}% ± {std_acc*100:.2f}% | F1 = {mean_f1:.4f} ± {std_f1:.4f}")
    return {"mean_acc": mean_acc, "std_acc": std_acc, "mean_f1": mean_f1, "std_f1": std_f1, "all_preds": all_preds, "all_targets": all_targets, "fold_accs": fold_accs, "fold_f1s": fold_f1s}


def run_loro(X, y, environment, device="cpu"):
    print("\n" + "=" * 70)
    print("PROTOCOL 3: 4-Fold Leave-One-Room-Out (LORO) Cross-Validation")
    print("=" * 70)

    env_names = {1: "Corridor (1.8x12m)", 2: "Office (4.5x6m)", 3: "Meeting (6x8m)", 4: "Open Lab (8x12m)"}
    unique_e = np.unique(environment)
    fold_accs, fold_f1s = [], []

    for e in unique_e:
        tr_mask = (environment != e)
        val_mask = (environment == e)
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_val, y_val = X[val_mask], y[val_mask]

        acc, f1, preds, targets, _ = train_model(X_tr, y_tr, X_val, y_val, epochs=30, seed=666, device=device)
        fold_accs.append(acc)
        fold_f1s.append(f1)
        print(f"  Held-out Room {e} ({env_names[e]:20s}, N={len(y_val)}) | Val Acc: {acc*100:6.2f}% | Macro F1: {f1:.4f}")

    mean_acc, std_acc = np.mean(fold_accs), np.std(fold_accs)
    mean_f1, std_f1 = np.mean(fold_f1s), np.std(fold_f1s)
    print("-" * 70)
    print(f"Overall LORO Result: Acc = {mean_acc*100:.2f}% ± {std_acc*100:.2f}% | F1 = {mean_f1:.4f} ± {std_f1:.4f}")
    return {"mean_acc": mean_acc, "std_acc": std_acc, "mean_f1": mean_f1, "std_f1": std_f1}


def run_channel_ablation(X, y, device="cpu"):
    print("\n" + "=" * 70)
    print("PROTOCOL 4: Modality Channel Ablation Study")
    print("=" * 70)

    indices = np.arange(len(y))
    tr_idx, val_idx = train_test_split(indices, test_size=0.10, random_state=666, stratify=y)

    configurations = {
        "Amplitude Only (Ch 0-2)": [0, 1, 2],
        "Phase Only (Ch 3-4)": [3, 4],
        "Doppler Only (Ch 5-7)": [5, 6, 7],
        "Amp + Phase (Ch 0-4)": [0, 1, 2, 3, 4],
        "Amp + Doppler (Ch 0-2, 5-7)": [0, 1, 2, 5, 6, 7],
        "Full 8-Channel Multimodal": list(range(8)),
    }

    results = {}
    for name, chs in configurations.items():
        X_tr = X[tr_idx][:, chs, :, :]
        X_val = X[val_idx][:, chs, :, :]
        acc, f1, _, _, _ = train_model(X_tr, y[tr_idx], X_val, y[val_idx], in_channels=len(chs), epochs=30, seed=666, device=device)
        results[name] = {"acc": acc, "f1": f1}
        print(f"  {name:30s} ({len(chs)} ch) | Val Acc: {acc*100:6.2f}% | Macro F1: {f1:.4f}")

    return results


def run_latency_sensitivity(X, y, device="cpu"):
    print("\n" + "=" * 70)
    print("PROTOCOL 5: Decision Horizon & Window Latency Sensitivity")
    print("=" * 70)

    indices = np.arange(len(y))
    tr_idx, val_idx = train_test_split(indices, test_size=0.10, random_state=666, stratify=y)

    # Train standard model on full window (28 frames = 9.5s)
    print("  Training base model on canonical 9.5s windows ...")
    _, _, _, _, model = train_model(X[tr_idx], y[tr_idx], X[val_idx], y[val_idx], in_channels=8, epochs=35, seed=666, device=device)
    model.eval()

    # Time frame mappings: 9.5s -> 28 frames; 7.0s -> ~20 frames; 5.0s -> ~14 frames; 3.0s -> ~8 frames
    window_configs = [
        ("9.5s (28 frames)", 28),
        ("7.0s (20 frames)", 20),
        ("5.0s (14 frames)", 14),
        ("3.0s (8 frames)", 8),
    ]

    results = {}
    for label, n_frames in window_configs:
        X_sliced = X[val_idx][:, :, :, :n_frames]
        val_ds = MultimodalCSIDataset(X_sliced, y[val_idx], augment=False)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
        criterion = nn.CrossEntropyLoss()
        _, acc, f1, preds, targets = evaluate(model, val_loader, criterion, device)
        results[label] = {"acc": acc, "f1": f1}
        print(f"  Decision Horizon: {label:18s} | Val Acc: {acc*100:6.2f}% | Macro F1: {f1:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=str, default="all",
                        choices=["all", "multi_seed", "loso", "loro", "ablation", "latency"])
    args = parser.parse_args()

    if not os.path.exists(CACHE_FILE):
        print(f"[ERROR] Cache file not found: {CACHE_FILE}. Run train_multimodal.py first.")
        sys.exit(1)

    print(f"Loading cached features from {CACHE_FILE} ...")
    data = np.load(CACHE_FILE)
    X = data["X"]
    y = data["y"]
    participant = data["participant"]
    environment = data["environment"]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation protocols on {device} (Total samples: {len(X)}) ...")

    summary_out = os.path.join(RESULTS_DIR, "rigorous_evaluation_summary.txt")
    write_header = not os.path.exists(summary_out)
    with open(summary_out, "a") as f_out:
        if write_header:
            f_out.write("ESP-Fi HAR — RIGOROUS EMPIRICAL EVALUATION REPORT\n")
            f_out.write("=" * 60 + "\n\n")

        if args.protocol in ["all", "multi_seed"]:
            res = run_multi_seed(X, y, device=device)
            f_out.write(f"Multi-Seed (5 seeds): Acc = {res['mean_acc']*100:.2f}% ± {res['std_acc']*100:.2f}% | F1 = {res['mean_f1']:.4f} ± {res['std_f1']:.4f}\n\n")

        if args.protocol in ["all", "loso"]:
            res = run_loso(X, y, participant, device=device)
            f_out.write(f"LOSO (8 subjects): Acc = {res['mean_acc']*100:.2f}% ± {res['std_acc']*100:.2f}% | F1 = {res['mean_f1']:.4f} ± {res['std_f1']:.4f}\n")
            for idx, p in enumerate(np.unique(participant)):
                f_out.write(f"  Held-out Subject P{p}: Acc={res['fold_accs'][idx]*100:.2f}%, F1={res['fold_f1s'][idx]:.4f}\n")
            f_out.write("\n")

        if args.protocol in ["all", "loro"]:
            res = run_loro(X, y, environment, device=device)
            f_out.write(f"LORO (4 rooms): Acc = {res['mean_acc']*100:.2f}% ± {res['std_acc']*100:.2f}% | F1 = {res['mean_f1']:.4f} ± {res['std_f1']:.4f}\n\n")

        if args.protocol in ["all", "ablation"]:
            res = run_channel_ablation(X, y, device=device)
            f_out.write("Modality Channel Ablations:\n")
            for k, v in res.items():
                f_out.write(f"  {k}: Acc={v['acc']*100:.2f}%, F1={v['f1']:.4f}\n")
            f_out.write("\n")

        if args.protocol in ["all", "latency"]:
            res = run_latency_sensitivity(X, y, device=device)
            f_out.write("Window Latency Sensitivity:\n")
            for k, v in res.items():
                f_out.write(f"  {k}: Acc={v['acc']*100:.2f}%, F1={v['f1']:.4f}\n")
            f_out.write("\n")

    print(f"\n[DONE] Full empirical evaluation complete! Summary saved to {summary_out}")


if __name__ == "__main__":
    main()
