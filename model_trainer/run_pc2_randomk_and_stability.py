#!/usr/bin/env python3
"""
PC 2 Phase-2 ROCm GPU Script (AMD RX 6600 gfx1032, pre-registered 10 seeds):
  1. random_k4          : Train RandomK (K=4 deterministic per-seed/fold random 4 subcarriers)
                          on 10-seed in-domain AND 10-seed 4-fold LORO, using the exact recipe
                          and cached espfi_per_sc_stft_fp16.npy from run_10seed_rocm_suite.py.
                          Compares paired against LearnedGateK (K=4) from exp_10seed_rocm_suite.json.
  2. selector_stability : Train SubcarrierSelectorNet (K in {4, 8, 16}) across all 10 seeds
                          (in-domain and 4-fold LORO), record selected top-K subcarrier indices
                          per test trial, 52-bin selection histograms, mean pairwise Jaccard
                          similarity (across seeds in ID and across rooms in LORO), and spectral
                          index spread (std of selected indices) vs. VarTopK & UniformK.

Output (resumable per task/K/seed):
  model_trainer/model_out/rigorous_audit/exp_pc2_randomk_stability.json
"""

import os
import json
import time
import argparse

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import build_audited_cache as bac
import run_rigorous_benchmarks as rrb
import run_subcarrier_pareto_and_learned as rsp

SEEDS_10 = [42, 123, 666, 777, 999, 101, 202, 303, 404, 505]
OUT_JSON = os.path.join(".", "model_out", "rigorous_audit", "exp_pc2_randomk_stability.json")
SUITE_10S_JSON = os.path.join(".", "model_out", "rigorous_audit", "exp_10seed_rocm_suite.json")


def save_json(obj):
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, OUT_JSON)


def load_json():
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            return json.load(f)
    return {}


def detect_device(req):
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        try:
            x = torch.randn(2, 8, 33, 28, device=dev)
            c = nn.Conv2d(8, 24, 3, padding=1).to(dev)
            g = nn.GRU(72, 36, batch_first=True, bidirectional=True).to(dev)
            _ = c(x).sum().item()
            _ = g(torch.randn(2, 28, 72, device=dev))[0].sum().item()
        except Exception as e:
            print(f"[ROCm fallback] cuDNN/MIOpen failed ({e}); disabling torch.backends.cudnn", flush=True)
            torch.backends.cudnn.enabled = False
        return dev
    return torch.device("cpu")


def mean_pairwise_jaccard(sets_list):
    if len(sets_list) < 2:
        return 1.0
    vals = []
    for i in range(len(sets_list)):
        si = sets_list[i]
        for j in range(i + 1, len(sets_list)):
            sj = sets_list[j]
            u = len(si | sj)
            vals.append(len(si & sj) / u if u > 0 else 1.0)
    return float(np.mean(vals))


def subset_features_from_indices(M_f16, idx_list, sc_indices):
    """Build (N, 8, 33, 28) features by averaging the given subcarrier indices."""
    M_sub = np.asarray(M_f16[idx_list][:, :, sc_indices, :, :], dtype=np.float32).mean(axis=2)
    X = np.log1p(np.maximum(M_sub, 0.0))
    mu = X.mean(axis=(2, 3), keepdims=True)
    sd = np.maximum(X.std(axis=(2, 3), keepdims=True), 1e-6)
    return ((X - mu) / sd).astype(np.float32)


def train_selector_with_indices(M_f16, desc, y, tr_idx, iv_idx, te_idx, K, seed, device, epochs=35):
    """Exact mirror of rsp._train_selector_core(joint=True), additionally returning chosen indices."""
    rrb.set_seed(seed)
    backbone = rrb.CSIMultimodalNet(in_channels=8, num_classes=rrb.NUM_CLASSES).to(device)
    selector = rsp.SubcarrierSelectorNet().to(device)

    d_tr_np = desc[tr_idx].astype(np.float32)
    mu_d = d_tr_np.mean(axis=0, keepdims=True)
    sd_d = np.maximum(d_tr_np.std(axis=0, keepdims=True), 1e-6)
    d_tr = torch.from_numpy((d_tr_np - mu_d) / sd_d)
    d_iv = torch.from_numpy((desc[iv_idx].astype(np.float32) - mu_d) / sd_d)
    d_te = torch.from_numpy((desc[te_idx].astype(np.float32) - mu_d) / sd_d)

    M_tr = torch.from_numpy(np.asarray(M_f16[tr_idx], dtype=np.float16))
    M_iv = torch.from_numpy(np.asarray(M_f16[iv_idx], dtype=np.float16))
    M_te = torch.from_numpy(np.asarray(M_f16[te_idx], dtype=np.float16))

    y_tr = torch.from_numpy(y[tr_idx]).long()
    y_iv_np = y[iv_idx]
    y_te_np = y[te_idx]

    ds = TensorDataset(M_tr, d_tr, y_tr)
    bs = 32
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)

    params = list(backbone.parameters()) + list(selector.parameters())
    opt = optim.AdamW(params, lr=1.2e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_iv_f1 = -1.0
    best_sel = None
    best_bb = None
    no_imp = 0

    for ep in range(epochs):
        temp = 1.5 * (0.35 / 1.5) ** (ep / max(1, epochs - 1))
        backbone.train()
        selector.train()
        for mb, db, yb in dl:
            mb = mb.to(device).float()
            db = db.to(device)
            yb = yb.to(device)
            w, probs, _ = selector(db, K, temp=temp, hard=True)
            x = rsp.aggregate_subset_tensor(rsp._weighted_sc_average(w, mb))
            logits = backbone(x)
            ce = crit(logits, yb)
            p_mean = probs.mean(dim=0).clamp_min(1e-8)
            div = (p_mean * torch.log(52.0 * p_mean)).sum()
            loss = ce + 0.05 * div
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()

        backbone.eval()
        selector.eval()
        yp = []
        with torch.no_grad():
            for start in range(0, len(iv_idx), bs):
                w, _, _ = selector(d_iv[start:start + bs].to(device), K, temp=0.35, hard=True)
                x = rsp.aggregate_subset_tensor(rsp._weighted_sc_average(w, M_iv[start:start + bs].to(device).float()))
                yp.extend(backbone(x).argmax(1).cpu().numpy())
        iv_f1 = f1_score(y_iv_np, yp, average="macro", zero_division=0)
        if iv_f1 > best_iv_f1:
            best_iv_f1 = iv_f1
            best_sel = {k: v.detach().cpu().clone() for k, v in selector.state_dict().items()}
            best_bb = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= rrb.PATIENCE:
                break

    selector.load_state_dict(best_sel)
    backbone.load_state_dict(best_bb)
    selector.eval()
    backbone.eval()

    yp, chosen_list = [], []
    with torch.no_grad():
        for start in range(0, len(te_idx), bs):
            w, _, topk_idx = selector(d_te[start:start + bs].to(device), K, temp=0.35, hard=True)
            x = rsp.aggregate_subset_tensor(rsp._weighted_sc_average(w, M_te[start:start + bs].to(device).float()))
            yp.extend(backbone(x).argmax(1).cpu().numpy())
            chosen_list.append(topk_idx.cpu().numpy())

    yt = np.asarray(y_te_np, dtype=np.int64)
    yp = np.asarray(yp, dtype=np.int64)
    chosen = np.concatenate(chosen_list, axis=0)  # (N_test, K)
    hist = np.bincount(chosen.reshape(-1), minlength=52).astype(int)
    top_k_modal = [int(i) for i in np.argsort(-hist)[:K]]
    return {
        "acc": float(accuracy_score(yt, yp) * 100.0),
        "f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
        "fall_recall": float(recall_score(yt, yp, labels=[1], average=None, zero_division=0)[0] * 100.0),
        "hist_52": hist.tolist(),
        "modal_topk": top_k_modal,
        "mean_within_trial_std_idx": float(np.mean(np.std(chosen.astype(float), axis=1))),
        "unique_selected_subcarriers": int(np.sum(hist > 0)),
        "y_true": yt,
        "y_pred": yp,
    }


def paired_summary(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    sd = float(np.std(d, ddof=1))
    t_stat, p_t = stats.ttest_rel(a, b)
    p_w = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d)[1])
    t_crit = float(stats.t.ppf(0.975, df=len(d) - 1))
    se = sd / np.sqrt(len(d))
    return {
        "delta_pp": round(float(np.mean(d)), 3),
        "ci95_pp": [round(float(np.mean(d) - t_crit * se), 3), round(float(np.mean(d) + t_crit * se), 3)],
        "cohens_dz": round(float(np.mean(d) / sd) if sd > 0 else 0.0, 3),
        "t_stat": round(float(t_stat), 4),
        "p_raw": float(p_t),
        "p_wilcox": p_w,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./ESP-Fi_dataset")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", default="random_k4,selector_stability")
    args = ap.parse_args()

    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    device = detect_device(args.device)
    t0 = time.time()

    results = load_json()
    results["device"] = str(device)
    results["seeds"] = SEEDS_10
    results["epochs"] = args.epochs
    results["torch_version"] = torch.__version__

    data_dir = args.data_dir
    if not os.path.exists(data_dir) and os.path.exists(os.path.join("..", "data")):
        data_dir = os.path.join("..", "data")
    M_f16, desc, y_sc, part_sc, env_sc = rsp.build_or_load_per_sc_cache(data_dir, args.workers)
    unique_envs = sorted(np.unique(env_sc).tolist())
    idx_all = np.arange(len(y_sc))

    # Build deterministic identical splits as run_10seed_rocm_suite.py
    splits = {}
    for seed in SEEDS_10:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, stratify=y_sc, random_state=seed)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), stratify=y_sc[trval_idx], random_state=seed + 1000)
        splits[seed] = (tr_idx, iv_idx, te_idx)

    # ------------------------------------------------------------------
    # TASK A: RandomK (K=4) 10-seed ID + 10-seed 4-fold LORO
    # ------------------------------------------------------------------
    if "random_k4" in tasks:
        print("\n=== TASK A: 10-Seed RandomK (K=4) ID + 4-Fold LORO ===", flush=True)
        rk = results.setdefault("random_k4", {"id": {"per_seed": []}, "loro": {"per_seed": []}})
        done_id = {r["seed"] for r in rk["id"]["per_seed"]}
        for seed in SEEDS_10:
            if seed in done_id:
                continue
            rng = np.random.default_rng(7000 + seed)
            sc_idx = sorted(rng.choice(52, size=4, replace=False).tolist())
            Xs = subset_features_from_indices(M_f16, idx_all, sc_idx)
            tr_idx, iv_idx, te_idx = splits[seed]
            res = rrb.train_leakage_free(Xs[tr_idx], y_sc[tr_idx], Xs[iv_idx], y_sc[iv_idx], Xs[te_idx], y_sc[te_idx],
                                         arch_name="multimodal", seed=seed, epochs=args.epochs, device=device, verbose=False)
            fr = float(recall_score(res["y_true"], res["y_pred"], labels=[1], average=None, zero_division=0)[0] * 100.0)
            rk["id"]["per_seed"].append({
                "seed": seed, "selected_sc": sc_idx,
                "acc": round(res["acc"] * 100.0, 4), "f1": round(res["f1"] * 100.0, 4), "fall_recall": round(fr, 4),
            })
            rk["id"]["per_seed"].sort(key=lambda x: x["seed"])
            save_json(results)
            print(f"  [RandomK4-ID s={seed}] sc={sc_idx} -> {res['acc']*100:.2f}% (FR={fr:.1f}%)", flush=True)

        done_loro = {r["seed"] for r in rk["loro"]["per_seed"]}
        for seed in SEEDS_10:
            if seed in done_loro:
                continue
            yt_all, yp_all, fold_accs, fold_scs = [], [], [], []
            for e in unique_envs:
                rng = np.random.default_rng(9000 + seed * 10 + int(e))
                sc_idx = sorted(rng.choice(52, size=4, replace=False).tolist())
                fold_scs.append(sc_idx)
                Xs = subset_features_from_indices(M_f16, idx_all, sc_idx)
                te_idx = np.where(env_sc == e)[0]
                tr_full = np.where(env_sc != e)[0]
                tr_idx, iv_idx = train_test_split(tr_full, test_size=0.15, stratify=y_sc[tr_full], random_state=seed + int(e))
                res = rrb.train_leakage_free(Xs[tr_idx], y_sc[tr_idx], Xs[iv_idx], y_sc[iv_idx], Xs[te_idx], y_sc[te_idx],
                                             arch_name="multimodal", seed=seed, epochs=args.epochs, device=device, verbose=False)
                fold_accs.append(round(res["acc"] * 100.0, 2))
                yt_all.append(res["y_true"])
                yp_all.append(res["y_pred"])
            yt_p = np.concatenate(yt_all)
            yp_p = np.concatenate(yp_all)
            p_acc = float(accuracy_score(yt_p, yp_p) * 100.0)
            p_f1 = float(f1_score(yt_p, yp_p, average="macro", zero_division=0) * 100.0)
            p_fr = float(recall_score(yt_p, yp_p, labels=[1], average=None, zero_division=0)[0] * 100.0)
            rk["loro"]["per_seed"].append({
                "seed": seed, "fold_selected_sc": fold_scs, "per_room_acc": fold_accs,
                "acc": round(p_acc, 4), "f1": round(p_f1, 4), "fall_recall": round(p_fr, 4),
            })
            rk["loro"]["per_seed"].sort(key=lambda x: x["seed"])
            save_json(results)
            print(f"  [RandomK4-LORO s={seed}] -> {p_acc:.2f}% (FR={p_fr:.1f}%)", flush=True)

        # Summary + paired comparison against LearnedGateK K=4 from exp_10seed_rocm_suite.json
        for split_name in ("id", "loro"):
            recs = rk[split_name]["per_seed"]
            rk[split_name]["acc_mean"] = round(float(np.mean([r["acc"] for r in recs])), 4)
            rk[split_name]["acc_std"] = round(float(np.std([r["acc"] for r in recs], ddof=1)), 4)
            rk[split_name]["f1_mean"] = round(float(np.mean([r["f1"] for r in recs])), 4)
            rk[split_name]["fall_recall_mean"] = round(float(np.mean([r["fall_recall"] for r in recs])), 4)
        if os.path.exists(SUITE_10S_JSON):
            s10 = json.load(open(SUITE_10S_JSON))
            for split_name, key in (("id", "subcarrier_id_10seed"), ("loro", "subcarrier_loro_10seed")):
                lg_recs = sorted(s10[key]["4"]["LearnedGateK"]["per_seed"], key=lambda r: r["seed"])
                rk_recs = sorted(rk[split_name]["per_seed"], key=lambda r: r["seed"])
                rk[split_name]["learned_minus_random_k4"] = paired_summary([r["acc"] for r in lg_recs], [r["acc"] for r in rk_recs])
        save_json(results)

    # ------------------------------------------------------------------
    # TASK B: Selector Stability & Selected Subcarrier Histograms
    # ------------------------------------------------------------------
    if "selector_stability" in tasks:
        print("\n=== TASK B: 10-Seed Selector Stability (Jaccard & Spectral Spread) ===", flush=True)
        stab = results.setdefault("selector_stability", {"id": {}, "loro": {}})
        # Reference VarTopK / UniformK spreads (deterministic from training descriptors)
        ref_spread = {}
        for K in (4, 8, 16):
            unif_idx = np.linspace(0, 51, K).round().astype(int)
            # Compute global VarTopK for reference only (fold-wise stored below for Learned)
            var_score = desc[:, :, 1].mean(axis=0)
            var_idx = np.argsort(-var_score)[:K]
            ref_spread[str(K)] = {
                "UniformK_indices": unif_idx.tolist(),
                "UniformK_std_idx": round(float(np.std(unif_idx)), 2),
                "VarTopK_global_indices": var_idx.tolist(),
                "VarTopK_global_std_idx": round(float(np.std(var_idx)), 2),
            }
        stab["reference_spread"] = ref_spread

        for K in (4, 8, 16):
            ks = str(K)
            # In-domain 10 seeds
            id_entry = stab["id"].setdefault(ks, {"per_seed": []})
            done = {r["seed"] for r in id_entry["per_seed"]}
            for seed in SEEDS_10:
                if seed in done:
                    continue
                tr_idx, iv_idx, te_idx = splits[seed]
                r = train_selector_with_indices(M_f16, desc, y_sc, tr_idx, iv_idx, te_idx, K, seed, device, epochs=args.epochs)
                id_entry["per_seed"].append({
                    "seed": seed, "acc": round(r["acc"], 4), "f1": round(r["f1"], 4),
                    "fall_recall": round(r["fall_recall"], 4),
                    "hist_52": r["hist_52"], "modal_topk": r["modal_topk"],
                    "mean_within_trial_std_idx": round(r["mean_within_trial_std_idx"], 3),
                    "unique_selected_subcarriers": r["unique_selected_subcarriers"],
                })
                id_entry["per_seed"].sort(key=lambda x: x["seed"])
                save_json(results)
                print(f"  [Stab-ID K={K:2d} s={seed}] modal={r['modal_topk']} spread={r['mean_within_trial_std_idx']:.2f} acc={r['acc']:.2f}%", flush=True)

            total_hist = np.sum([r["hist_52"] for r in id_entry["per_seed"]], axis=0)
            modal_sets = [set(r["modal_topk"]) for r in id_entry["per_seed"]]
            id_entry["agg_hist_52"] = total_hist.tolist()
            id_entry["top_k_overall"] = [int(i) for i in np.argsort(-total_hist)[:K]]
            id_entry["pairwise_jaccard_across_seeds"] = round(mean_pairwise_jaccard(modal_sets), 4)
            id_entry["mean_within_trial_std_idx"] = round(float(np.mean([r["mean_within_trial_std_idx"] for r in id_entry["per_seed"]])), 3)
            save_json(results)

            # 4-fold LORO 10 seeds (cross-room Jaccard!)
            loro_entry = stab["loro"].setdefault(ks, {"per_seed": []})
            done_l = {r["seed"] for r in loro_entry["per_seed"]}
            for seed in SEEDS_10:
                if seed in done_l:
                    continue
                room_hists, room_modals, room_spreads = [], [], []
                yt_all, yp_all = [], []
                for e in unique_envs:
                    te_idx = np.where(env_sc == e)[0]
                    tr_full = np.where(env_sc != e)[0]
                    tr_idx, iv_idx = train_test_split(tr_full, test_size=0.15, stratify=y_sc[tr_full], random_state=seed + int(e))
                    r = train_selector_with_indices(M_f16, desc, y_sc, tr_idx, iv_idx, te_idx, K, seed, device, epochs=args.epochs)
                    room_hists.append(r["hist_52"])
                    room_modals.append(r["modal_topk"])
                    room_spreads.append(round(r["mean_within_trial_std_idx"], 3))
                    yt_all.append(r["y_true"])
                    yp_all.append(r["y_pred"])
                yt_p = np.concatenate(yt_all)
                yp_p = np.concatenate(yp_all)
                j_rooms = mean_pairwise_jaccard([set(m) for m in room_modals])
                loro_entry["per_seed"].append({
                    "seed": seed,
                    "acc": round(float(accuracy_score(yt_p, yp_p) * 100.0), 4),
                    "room_modal_topk": room_modals,
                    "room_hist_52": room_hists,
                    "room_spread_std_idx": room_spreads,
                    "jaccard_across_rooms": round(j_rooms, 4),
                })
                loro_entry["per_seed"].sort(key=lambda x: x["seed"])
                save_json(results)
                print(f"  [Stab-LORO K={K:2d} s={seed}] J_rooms={j_rooms:.3f} spread={np.mean(room_spreads):.2f}", flush=True)

            agg_l_hist = np.sum([np.sum(r["room_hist_52"], axis=0) for r in loro_entry["per_seed"]], axis=0)
            loro_entry["agg_hist_52"] = agg_l_hist.astype(int).tolist()
            loro_entry["mean_jaccard_across_rooms"] = round(float(np.mean([r["jaccard_across_rooms"] for r in loro_entry["per_seed"]])), 4)
            loro_entry["std_jaccard_across_rooms"] = round(float(np.std([r["jaccard_across_rooms"] for r in loro_entry["per_seed"]], ddof=1)), 4)
            loro_entry["mean_within_trial_std_idx"] = round(float(np.mean([np.mean(r["room_spread_std_idx"]) for r in loro_entry["per_seed"]])), 3)
            save_json(results)

    results["total_runtime_sec"] = round(time.time() - t0, 1)
    save_json(results)
    print(f"\nALL PHASE-2 DONE -> {OUT_JSON} ({results['total_runtime_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
