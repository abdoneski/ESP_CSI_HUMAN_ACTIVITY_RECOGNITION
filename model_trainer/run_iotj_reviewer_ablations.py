#!/usr/bin/env python3
"""
IEEE IoT-J Reviewer Ablations (Windows + AMD DirectML / CUDA / CPU):
  1. stride22_gap_5seed   : 5-seed retrained stride=(2,2) + 2D GAP ablation
                            (no BiGRU, no temporal attention) vs. Full 157K.
  2. loro_k_sweep_5seed   : 5-seed 4-fold LORO for K in {4, 8, 16} (plus K=52
                            reference) comparing UniformK, VarTopK, and
                            LearnedGateK, with per-seed/per-room accuracy,
                            macro-F1, Fall Recall, SD, and paired t-tests.
  3. label_shuffle_5seed  : 5-seed label-shuffle negative control (permuted
                            train labels, unpermuted test labels).

Resumable: writes incrementally to ./model_out/rigorous_audit/exp_iotj_reviewer_ablations.json.
"""

import argparse
import json
import os
import time

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import run_rigorous_benchmarks as rrb
import run_subcarrier_pareto_and_learned as rsp

OUT_DIR = os.path.join(".", "model_out", "rigorous_audit")
OUT_JSON = os.path.join(OUT_DIR, "exp_iotj_reviewer_ablations.json")

SEEDS = [42, 123, 666, 777, 999]
LORO_KS = [4, 8, 16]


class CSIStride22GAPNet(nn.Module):
    """Retrained control replacing anisotropic stride=(2,1)+BiGRU+Attn with stride=(2,2)+2D GAP."""

    def __init__(self, in_channels=8, num_classes=7, c1=24, c2=48, c3=72):
        super().__init__()
        self.input_channel_se = rrb.SEBlock(in_channels, reduction=2)
        self.stage1 = rrb.ResConvBlock(in_channels, c1, stride=(1, 1), use_se=True)
        self.stage2 = rrb.ResConvBlock(c1, c2, stride=(2, 2), use_se=True)
        self.stage3 = rrb.ResConvBlock(c2, c3, stride=(2, 2), use_se=True)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.LayerNorm(c3),
            nn.Linear(c3, 64),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.input_channel_se(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        ctx = self.gap(x).flatten(1)
        return self.classifier(ctx)


def train_custom_model(
    model, X_tr, y_tr, X_iv, y_iv, X_te, y_te,
    seed=666, epochs=35, patience=None, batch_size=None,
    use_aug=True, device="cpu",
):
    if patience is None:
        patience = rrb.PATIENCE
    if batch_size is None:
        batch_size = rrb.BATCH_SIZE

    rrb.set_seed(seed)
    model = model.to(device)

    tr_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X_tr)), torch.from_numpy(y_tr))
    iv_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X_iv)), torch.from_numpy(y_iv))
    te_ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X_te)), torch.from_numpy(y_te))

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0)
    iv_loader = DataLoader(iv_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss(label_smoothing=rrb.LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=rrb.LR, weight_decay=rrb.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_iv_f1 = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            if use_aug:
                xb = rrb.augment_batch(xb)
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
        scheduler.step()

        _, _, iv_f1, _, _ = rrb.eval_loader(model, iv_loader, criterion, device)
        if iv_f1 > best_iv_f1:
            best_iv_f1 = iv_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    _, te_acc, te_f1, y_true, y_pred = rrb.eval_loader(model, te_loader, criterion, device)
    fr = float(recall_score(y_true, y_pred, labels=[1], average=None, zero_division=0)[0])
    return {
        "acc": float(te_acc),
        "f1": float(te_f1),
        "fall_recall": fr,
        "best_epoch": int(best_epoch),
        "params": int(sum(p.numel() for p in model.parameters())),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def _save(obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(obj, f, indent=2)


def _load_full_ref_accs():
    s1_path = os.path.join(OUT_DIR, "stage1_baselines.json")
    if os.path.exists(s1_path):
        with open(s1_path) as f:
            s1 = json.load(f)
        if "Multimodal_8ch" in s1 and "runs" in s1["Multimodal_8ch"]:
            return [float(r["acc"]) * 100.0 for r in s1["Multimodal_8ch"]["runs"]]
    # Verified canonical 5-seed Full 157K fallback from stage1_baselines.json
    return [89.7321, 88.3929, 91.0714, 87.0536, 87.5000]


def main():
    parser = argparse.ArgumentParser(description="IEEE IoT-J Reviewer Ablations (AMD DML / CUDA / CPU)")
    parser.add_argument("--data-dir", default=os.path.join("..", "data"), help="Path to ESP-Fi_dataset (if cache missing)")
    parser.add_argument("--device", default="auto", choices=["auto", "dml", "cuda", "cpu"], help="Compute device")
    parser.add_argument("--epochs", type=int, default=35, help="Max epochs per run (matches run_rigorous_benchmarks.py)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1), help="CPU workers for cache extraction")
    parser.add_argument("--tasks", default="stride22,shuffle,loro", help="Comma-separated tasks: stride22,shuffle,loro")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device, device_label = rsp.select_device(args.device)
    tasks = {t.strip().lower() for t in args.tasks.split(",") if t.strip()}

    # Load existing resumable ledger if present
    results = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)
    results["device"] = device_label
    results["seeds"] = SEEDS
    results["epochs"] = args.epochs

    t_global = time.time()

    # Load per-SC cache (reused across all 3 tasks; auto-extracts if missing)
    data_dir = args.data_dir
    if not os.path.exists(data_dir) and os.path.exists(os.path.join(".", "ESP-Fi_dataset")):
        data_dir = os.path.join(".", "ESP-Fi_dataset")
    M_f16, desc, y, part, env = rsp.build_or_load_per_sc_cache(data_dir, args.workers)
    idx_all = np.arange(len(y))

    # Build exact 5-seed splits matching run_rigorous_benchmarks.py
    splits = {}
    for seed in SEEDS:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=seed + 1000, stratify=y[trval_idx])
        splits[seed] = (tr_idx, iv_idx, te_idx)

    # Full 52-subcarrier tensor (computed once if stride22 or shuffle requested)
    X52 = None
    if ("stride22" in tasks) or ("shuffle" in tasks):
        print("[Prep] Building Full52 tensor from cache...", flush=True)
        X52 = rsp.compute_subset_features(M_f16, desc, idx_all, 52, "Full52")

    # ------------------------------------------------------------------
    # TASK 1: 5-seed retrained stride=(2,2) + 2D GAP ablation
    # ------------------------------------------------------------------
    if "stride22" in tasks:
        print("\n=== TASK 1: 5-Seed Retrained stride=(2,2) + 2D GAP Ablation ===", flush=True)
        ref_accs = _load_full_ref_accs()
        per_seed = []
        t0 = time.time()
        for seed in SEEDS:
            tr_idx, iv_idx, te_idx = splits[seed]
            rrb.set_seed(seed)
            model = CSIStride22GAPNet(in_channels=8, num_classes=rrb.NUM_CLASSES)
            r = train_custom_model(
                model, X52[tr_idx], y[tr_idx], X52[iv_idx], y[iv_idx], X52[te_idx], y[te_idx],
                seed=seed, epochs=args.epochs, device=device,
            )
            per_seed.append({
                "seed": seed,
                "acc": round(r["acc"] * 100.0, 4),
                "f1": round(r["f1"] * 100.0, 4),
                "fall_recall": round(r["fall_recall"] * 100.0, 4),
                "best_epoch": r["best_epoch"],
                "params": r["params"],
            })
            print(f"  [stride22_gap seed={seed}] Acc={r['acc']*100:.2f}% | F1={r['f1']*100:.2f}% | FR={r['fall_recall']*100:.2f}% | params={r['params']}", flush=True)

        accs = [x["acc"] for x in per_seed]
        f1s = [x["f1"] for x in per_seed]
        frs = [x["fall_recall"] for x in per_seed]
        t_stat, p_val = stats.ttest_rel(accs, ref_accs)
        results["stride22_gap_5seed"] = {
            "params": per_seed[0]["params"],
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "fall_recall_mean": float(np.mean(frs)),
            "full_ref_acc_mean": float(np.mean(ref_accs)),
            "delta_vs_full_pp": float(np.mean(accs) - np.mean(ref_accs)),
            "paired_t_stat": float(t_stat),
            "paired_t_p": float(p_val),
            "per_seed": per_seed,
            "runtime_sec": round(time.time() - t0, 1),
        }
        _save(results)
        s = results["stride22_gap_5seed"]
        print(f"  => Summary: {s['acc_mean']:.2f}% ± {s['acc_std']:.2f}% (Δ={s['delta_vs_full_pp']:+.2f} pp, p={s['paired_t_p']:.4f})", flush=True)

    # ------------------------------------------------------------------
    # TASK 2: 5-seed label-shuffle negative control
    # ------------------------------------------------------------------
    if "shuffle" in tasks:
        print("\n=== TASK 2: 5-Seed Label-Shuffle Negative Control ===", flush=True)
        per_seed = []
        t0 = time.time()
        for seed in SEEDS:
            tr_idx, iv_idx, te_idx = splits[seed]
            rng = np.random.default_rng(seed + 5000)
            y_tr_shuf = rng.permutation(y[tr_idx])
            y_iv_shuf = rng.permutation(y[iv_idx])
            res = rrb.train_leakage_free(
                X52[tr_idx], y_tr_shuf, X52[iv_idx], y_iv_shuf, X52[te_idx], y[te_idx],
                arch_name="multimodal", seed=seed, epochs=args.epochs, device=device, verbose=False,
            )
            per_seed.append({
                "seed": seed,
                "acc": round(res["acc"] * 100.0, 4),
                "f1": round(res["f1"] * 100.0, 4),
            })
            print(f"  [shuffle seed={seed}] Acc={res['acc']*100:.2f}% | F1={res['f1']*100:.2f}%", flush=True)

        accs = [x["acc"] for x in per_seed]
        f1s = [x["f1"] for x in per_seed]
        results["label_shuffle_5seed"] = {
            "chance_level_pct": 100.0 / rrb.NUM_CLASSES,
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "per_seed": per_seed,
            "runtime_sec": round(time.time() - t0, 1),
        }
        _save(results)
        s = results["label_shuffle_5seed"]
        print(f"  => Summary: {s['acc_mean']:.2f}% ± {s['acc_std']:.2f}% (chance=14.29%)", flush=True)

    # ------------------------------------------------------------------
    # TASK 3: 5-seed 4-fold LORO K-sweep (K in {4, 8, 16} + K=52 ref)
    # ------------------------------------------------------------------
    if "loro" in tasks:
        print("\n=== TASK 3: 5-Seed 4-Fold LORO K-Sweep (K=4, 8, 16 + K=52 Ref) ===", flush=True)
        results.setdefault("loro_k_sweep_5seed", {})
        unique_envs = sorted(np.unique(env).tolist())
        # Precompute static subsets once
        X_cache = {
            ("52", "Full52"): rsp.compute_subset_features(M_f16, desc, idx_all, 52, "Full52")
        }
        for K in LORO_KS:
            for m in ("UniformK", "VarTopK"):
                X_cache[(str(K), m)] = rsp.compute_subset_features(M_f16, desc, idx_all, K, m)

        # Resume-aware K=52 + K in {4, 8, 16}
        def run_loro_config(k_str, method):
            existing = results["loro_k_sweep_5seed"].get(k_str, {}).get(method)
            if existing and len(existing.get("per_seed", [])) == len(SEEDS):
                print(f"  [Skip already complete] LORO K={k_str} {method}: {existing['acc_mean']:.2f}%", flush=True)
                return existing

            per_seed_entries = list(existing.get("per_seed", [])) if existing else []
            done_seeds = {e["seed"] for e in per_seed_entries}

            for seed in SEEDS:
                if seed in done_seeds:
                    continue
                ts = time.time()
                fold_accs, fold_f1s, fold_frs = [], [], []
                yt_all, yp_all = [], []
                for e in unique_envs:
                    te_idx = np.where(env == e)[0]
                    tr_full = np.where(env != e)[0]
                    tr_idx, iv_idx = train_test_split(
                        tr_full, test_size=0.15, stratify=y[tr_full], random_state=seed + int(e)
                    )
                    if method == "LearnedGateK":
                        r = rsp._train_selector_core(
                            None, M_f16, desc, y, tr_idx, iv_idx, te_idx, int(k_str), seed,
                            device=device, epochs=args.epochs, joint=True,
                        )
                    else:
                        X_sub = X_cache[(k_str, method)]
                        res = rrb.train_leakage_free(
                            X_sub[tr_idx], y[tr_idx], X_sub[iv_idx], y[iv_idx], X_sub[te_idx], y[te_idx],
                            arch_name="multimodal", seed=seed, epochs=args.epochs, device=device, verbose=False,
                        )
                        fr = float(recall_score(res["y_true"], res["y_pred"], labels=[1], average=None, zero_division=0)[0])
                        r = {"acc": res["acc"], "f1": res["f1"], "fall_recall": fr, "y_true": res["y_true"], "y_pred": res["y_pred"]}

                    fold_accs.append(round(r["acc"] * 100.0, 2))
                    fold_f1s.append(round(r["f1"] * 100.0, 2))
                    fold_frs.append(round(r["fall_recall"] * 100.0, 2))
                    yt_all.append(r["y_true"])
                    yp_all.append(r["y_pred"])

                yt_p = np.concatenate(yt_all)
                yp_p = np.concatenate(yp_all)
                p_acc = float(accuracy_score(yt_p, yp_p) * 100.0)
                p_f1 = float(f1_score(yt_p, yp_p, average="macro", zero_division=0) * 100.0)
                p_fr = float(recall_score(yt_p, yp_p, labels=[1], average=None, zero_division=0)[0] * 100.0)
                per_seed_entries.append({
                    "seed": seed,
                    "pooled_acc": round(p_acc, 4),
                    "pooled_f1": round(p_f1, 4),
                    "pooled_fall_recall": round(p_fr, 4),
                    "per_room_acc": fold_accs,
                    "per_room_fall_recall": fold_frs,
                })
                per_seed_entries.sort(key=lambda x: x["seed"])
                print(
                    f"  [LORO K={k_str:>2s} {method:<12s} seed={seed}] "
                    f"Acc={p_acc:.2f}% | F1={p_f1:.2f}% | FR={p_fr:.2f}% | Rooms={fold_accs} ({time.time()-ts:.1f}s)",
                    flush=True,
                )
                results["loro_k_sweep_5seed"].setdefault(k_str, {})[method] = {
                    "per_seed": per_seed_entries
                }
                _save(results)

            s_accs = [x["pooled_acc"] for x in per_seed_entries]
            s_f1s = [x["pooled_f1"] for x in per_seed_entries]
            s_frs = [x["pooled_fall_recall"] for x in per_seed_entries]
            entry = {
                "acc_mean": float(np.mean(s_accs)),
                "acc_std": float(np.std(s_accs, ddof=1)),
                "f1_mean": float(np.mean(s_f1s)),
                "f1_std": float(np.std(s_f1s, ddof=1)),
                "fall_recall_mean": float(np.mean(s_frs)),
                "fall_recall_std": float(np.std(s_frs, ddof=1)),
                "per_seed": per_seed_entries,
            }
            results["loro_k_sweep_5seed"].setdefault(k_str, {})[method] = entry
            _save(results)
            return entry

        ref52 = run_loro_config("52", "Full52")
        ref52_accs = [x["pooled_acc"] for x in ref52["per_seed"]]

        for K in LORO_KS:
            k_str = str(K)
            e_u = run_loro_config(k_str, "UniformK")
            e_v = run_loro_config(k_str, "VarTopK")
            e_l = run_loro_config(k_str, "LearnedGateK")

            a_u = [x["pooled_acc"] for x in e_u["per_seed"]]
            a_v = [x["pooled_acc"] for x in e_v["per_seed"]]
            a_l = [x["pooled_acc"] for x in e_l["per_seed"]]
            _, p_lv = stats.ttest_rel(a_l, a_v)
            _, p_lu = stats.ttest_rel(a_l, a_u)
            _, p_l52 = stats.ttest_rel(a_l, ref52_accs)
            results["loro_k_sweep_5seed"][k_str]["paired_comparisons"] = {
                "learned_minus_var_pp": float(np.mean(a_l) - np.mean(a_v)),
                "learned_vs_var_p": float(p_lv),
                "learned_minus_uniform_pp": float(np.mean(a_l) - np.mean(a_u)),
                "learned_vs_uniform_p": float(p_lu),
                "learned_minus_k52_pp": float(np.mean(a_l) - np.mean(ref52_accs)),
                "learned_vs_k52_p": float(p_l52),
            }
            _save(results)
            pc = results["loro_k_sweep_5seed"][k_str]["paired_comparisons"]
            print(
                f"  => K={K} LORO 5-seed: Learn={np.mean(a_l):.2f}%±{np.std(a_l, ddof=1):.2f}% | "
                f"Unif={np.mean(a_u):.2f}% | Var={np.mean(a_v):.2f}% | K52={np.mean(ref52_accs):.2f}% | "
                f"p(L>V)={pc['learned_vs_var_p']:.4f}, p(L>U)={pc['learned_vs_uniform_p']:.4f}, p(L>52)={pc['learned_vs_k52_p']:.4f}",
                flush=True,
            )

    results["total_runtime_sec"] = round(time.time() - t_global, 1)
    _save(results)
    print(f"\nDone! Saved all reviewer ablations to {OUT_JSON} in {results['total_runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
