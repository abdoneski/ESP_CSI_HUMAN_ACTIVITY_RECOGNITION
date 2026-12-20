#!/usr/bin/env python3
"""
10-Seed ROCm GPU Rigorous Benchmark Suite for IEEE IoT-J
(CachyOS + AMD RX 6600 gfx1032 w/ HSA_OVERRIDE_GFX_VERSION=10.3.0, CUDA, or CPU).

Pre-registered 10 seeds:
  Original 5: [42, 123, 666, 777, 999]
  New 5:      [101, 202, 303, 404, 505]

Resumable per task & per seed -> ./model_out/rigorous_audit/exp_10seed_rocm_suite.json

Tasks (--tasks baselines,channels,components,shuffle,subcarrier):
  1. baselines  : Full_157K, MatchedAmp_157K, ESPFiCNN_28K, Pub_CNN_BiLSTM,
                  Pub_DenseNet1D_LSTM, Lite_71K (+ Holm paired-t vs Full_157K).
  2. channels   : Amp+RawPhase (0-2,8-9), DopplerOnly (5-7), Amp+SanPhase (0-4),
                  Amp+AllDop (0-2,5-7), Full_SanConj (0-6,10) vs Full_157K (0-7).
  3. components : no_input_se, no_stage_se, no_gru, no_attn, stride22_gap vs Full_157K.
  4. shuffle    : 10-seed label-shuffle negative control vs 14.29% chance.
  5. subcarrier : 10-seed in-domain K in {1,4,8,16} + 10-seed 4-fold LORO K in {4,8,16,52}
                  (UniformK, VarTopK, LearnedGateK, Full52) with Fall Recall & paired-t.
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

import build_audited_cache as bac
import run_rigorous_benchmarks as rrb
import eval_protocol_completeness_holm as eph
import run_iotj_reviewer_ablations as ria
import run_subcarrier_pareto_and_learned as rsp

SEEDS_10 = [42, 123, 666, 777, 999, 101, 202, 303, 404, 505]
OUT_DIR = os.path.join(".", "model_out", "rigorous_audit")
OUT_JSON = os.path.join(OUT_DIR, "exp_10seed_rocm_suite.json")
CACHE_11CH = os.path.join(".", "cache", "espfi_audited_11ch_cache.npz")


def select_rocm_or_best_device(requested="auto"):
    """Prefer ROCm/CUDA with Conv2d+BiGRU backward smoke test and MIOpen RNN fallback."""
    if requested == "cpu":
        print("[Device] Forced CPU.", flush=True)
        return torch.device("cpu"), "cpu"

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        dev = torch.device("cuda")
        for disable_cudnn in (False, True):
            try:
                if disable_cudnn:
                    torch.backends.cudnn.enabled = False
                m = rrb.CSIMultimodalNet(in_channels=8, num_classes=7).to(dev)
                x = torch.randn(4, 8, 33, 28, device=dev)
                y = torch.randint(0, 7, (4,), device=dev)
                loss = nn.CrossEntropyLoss()(m(x), y)
                loss.backward()
                torch.cuda.synchronize()
                tag = f"cuda:{name}" + (" (no_miopen)" if disable_cudnn else "")
                print(f"[Device] Smoke test PASSED -> {tag}", flush=True)
                return dev, tag
            except Exception as exc:
                print(f"[Device] GPU test (disable_cudnn={disable_cudnn}) failed: {exc}", flush=True)

    print("[Device] Falling back to CPU.", flush=True)
    return torch.device("cpu"), "cpu"


def holm_adjust(p_values):
    """Step-down Holm-Bonferroni correction."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj.tolist()


def save_json(obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(obj, f, indent=2)


def load_or_build_11ch(data_dir):
    if not os.path.exists(CACHE_11CH):
        print(f"[Cache] {CACHE_11CH} missing; building via build_audited_cache.py from {data_dir}...", flush=True)
        bac.DATA_ROOT = data_dir
        bac.main()
    c = np.load(CACHE_11CH)
    return c["X"].astype(np.float32), c["y"].astype(np.int64), c["participant"].astype(np.int32), c["environment"].astype(np.int32)


def train_model_fast(model, X_tr, y_tr, X_iv, y_iv, X_te, y_te, seed, epochs, device):
    return ria.train_custom_model(
        model, X_tr, y_tr, X_iv, y_iv, X_te, y_te,
        seed=seed, epochs=epochs, device=device,
    )


def summarize_runs(per_seed):
    accs = [x["acc"] for x in per_seed]
    f1s = [x["f1"] for x in per_seed]
    frs = [x["fall_recall"] for x in per_seed]
    return {
        "n_seeds": len(per_seed),
        "params": per_seed[0].get("params"),
        "acc_mean": round(float(np.mean(accs)), 4),
        "acc_std": round(float(np.std(accs, ddof=1)), 4) if len(accs) > 1 else 0.0,
        "f1_mean": round(float(np.mean(f1s)), 4),
        "f1_std": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
        "fall_recall_mean": round(float(np.mean(frs)), 4),
        "fall_recall_std": round(float(np.std(frs, ddof=1)), 4) if len(frs) > 1 else 0.0,
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description="10-Seed ROCm Suite for IEEE IoT-J")
    parser.add_argument("--data-dir", default=os.path.join(".", "ESP-Fi_dataset"), help="Path to ESP-Fi_dataset")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--tasks", default="baselines,channels,components,shuffle,subcarrier")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device, dev_label = select_rocm_or_best_device(args.device)
    tasks = {t.strip().lower() for t in args.tasks.split(",") if t.strip()}

    results = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)
    results["device"] = dev_label
    results["seeds"] = SEEDS_10
    results["epochs"] = args.epochs
    results["torch_version"] = torch.__version__

    t_global = time.time()
    X11, y_all, part_all, env_all = load_or_build_11ch(args.data_dir)
    idx_all = np.arange(len(y_all))

    splits = {}
    for seed in SEEDS_10:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y_all)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=seed + 1000, stratify=y_all[trval_idx])
        splits[seed] = (tr_idx, iv_idx, te_idx)

    def run_variant_10seed(section, key, X_feat, model_fn, shuffle_train=False):
        sec = results.setdefault(section, {})
        existing = sec.get(key, {}).get("per_seed", [])
        done = {e["seed"] for e in existing}
        if len(done) == len(SEEDS_10):
            print(f"  [Skip] {section}/{key} already 10/10: {sec[key]['acc_mean']:.2f}%", flush=True)
            return sec[key]

        per_seed = list(existing)
        t0 = time.time()
        for seed in SEEDS_10:
            if seed in done:
                continue
            tr_idx, iv_idx, te_idx = splits[seed]
            y_tr, y_iv = y_all[tr_idx], y_all[iv_idx]
            if shuffle_train:
                rng = np.random.default_rng(seed + 5000)
                y_tr = rng.permutation(y_tr)
                y_iv = rng.permutation(y_iv)
            rrb.set_seed(seed)
            m = model_fn(X_feat.shape[1])
            r = train_model_fast(m, X_feat[tr_idx], y_tr, X_feat[iv_idx], y_iv, X_feat[te_idx], y_all[te_idx], seed, args.epochs, device)
            per_seed.append({
                "seed": seed,
                "acc": round(r["acc"] * 100.0, 4),
                "f1": round(r["f1"] * 100.0, 4),
                "fall_recall": round(r["fall_recall"] * 100.0, 4),
                "params": r["params"],
            })
            per_seed.sort(key=lambda x: x["seed"])
            sec[key] = summarize_runs(per_seed)
            save_json(results)
            print(f"  [{section}/{key} s={seed}] Acc={r['acc']*100:.2f}% | F1={r['f1']*100:.2f}% | FR={r['fall_recall']*100:.2f}%", flush=True)

        print(f"  => {section}/{key}: {sec[key]['acc_mean']:.2f}% ± {sec[key]['acc_std']:.2f}% ({time.time()-t0:.1f}s)", flush=True)
        return sec[key]

    X_8ch = X11[:, :8]
    X_amp = X11[:, :3]

    # 1. BASELINES (10-seed)
    if "baselines" in tasks:
        print("\n=== TASK 1: 10-Seed Main Baselines ===", flush=True)
        run_variant_10seed("baselines", "Full_157K", X_8ch, lambda c: rrb.CSIMultimodalNet(in_channels=c, num_classes=7))
        run_variant_10seed("baselines", "MatchedAmp_157K", X_amp, lambda c: rrb.CSIMultimodalNet(in_channels=c, c1=26, c2=48, c3=72, num_classes=7))
        run_variant_10seed("baselines", "ESPFiCNN_28K", X_amp, lambda c: rrb.ESPFiCNN(in_channels=c, num_classes=7))
        run_variant_10seed("baselines", "Pub_CNN_BiLSTM", X_amp, lambda c: eph.PublishedCNNBiLSTM(in_channels=c, num_classes=7))
        run_variant_10seed("baselines", "Pub_DenseNet1D_LSTM", X_amp, lambda c: eph.PublishedDenseNet1DLSTM(in_channels=c, num_classes=7))
        run_variant_10seed("baselines", "Lite_71K", X_8ch, lambda c: rrb.CSIMultimodalNet(in_channels=c, c1=16, c2=32, c3=48, num_classes=7))

        # Holm-Bonferroni paired t-tests (m=5)
        full_accs = [x["acc"] for x in results["baselines"]["Full_157K"]["per_seed"]]
        comps = ["MatchedAmp_157K", "ESPFiCNN_28K", "Pub_CNN_BiLSTM", "Pub_DenseNet1D_LSTM", "Lite_71K"]
        raw_p, rows = [], []
        for name in comps:
            b_accs = [x["acc"] for x in results["baselines"][name]["per_seed"]]
            t_st, pv = stats.ttest_rel(full_accs, b_accs)
            raw_p.append(float(pv))
            rows.append({"comparison": f"Full_157K vs {name}", "delta_pp": round(float(np.mean(full_accs) - np.mean(b_accs)), 4), "t_stat": round(float(t_st), 4), "p_raw": float(pv)})
        adj_p = holm_adjust(raw_p)
        for row, pa in zip(rows, adj_p):
            row["p_holm"] = pa
        results["baselines_holm_tests"] = rows
        save_json(results)

    # 2. CHANNEL ABLATIONS (10-seed)
    if "channels" in tasks:
        print("\n=== TASK 2: 10-Seed 8-Channel Physics Ablations ===", flush=True)
        full_ref = results.get("baselines", {}).get("Full_157K")
        if full_ref is None or len(full_ref["per_seed"]) < len(SEEDS_10):
            full_ref = run_variant_10seed("baselines", "Full_157K", X_8ch, lambda c: rrb.CSIMultimodalNet(in_channels=c, num_classes=7))
        ch_sets = {
            "Amp_RawPhase": [0, 1, 2, 8, 9],
            "DopplerOnly": [5, 6, 7],
            "Amp_SanPhase": [0, 1, 2, 3, 4],
            "Amp_AllDop": [0, 1, 2, 5, 6, 7],
            "Full_SanConj": [0, 1, 2, 3, 4, 5, 6, 10],
        }
        for cname, cols in ch_sets.items():
            run_variant_10seed("channels", cname, X11[:, cols], lambda c: rrb.CSIMultimodalNet(in_channels=c, num_classes=7))
        full_accs = [x["acc"] for x in full_ref["per_seed"]]
        amp_accs = [x["acc"] for x in results["baselines"]["MatchedAmp_157K"]["per_seed"]] if "MatchedAmp_157K" in results.get("baselines", {}) else None
        tests = {}
        for cname in ch_sets:
            ca = [x["acc"] for x in results["channels"][cname]["per_seed"]]
            _, p_f = stats.ttest_rel(full_accs, ca)
            entry = {"delta_vs_full_pp": round(float(np.mean(ca) - np.mean(full_accs)), 4), "p_vs_full": float(p_f)}
            if amp_accs is not None:
                _, p_a = stats.ttest_rel(ca, amp_accs)
                entry["delta_vs_amp_pp"] = round(float(np.mean(ca) - np.mean(amp_accs)), 4)
                entry["p_vs_amp"] = float(p_a)
            tests[cname] = entry
        results["channels_paired_tests"] = tests
        save_json(results)

    # 3. COMPONENT ABLATIONS (10-seed, incl. stride22_gap)
    if "components" in tasks:
        print("\n=== TASK 3: 10-Seed Architectural Component Ablations ===", flush=True)
        full_ref = results.get("baselines", {}).get("Full_157K")
        if full_ref is None or len(full_ref["per_seed"]) < len(SEEDS_10):
            full_ref = run_variant_10seed("baselines", "Full_157K", X_8ch, lambda c: rrb.CSIMultimodalNet(in_channels=c, num_classes=7))
        comp_builders = {
            "no_input_se": lambda c: rrb.CSIMultimodalNet(in_channels=c, use_input_se=False, num_classes=7),
            "no_stage_se": lambda c: rrb.CSIMultimodalNet(in_channels=c, use_stage_se=False, num_classes=7),
            "no_gru": lambda c: rrb.CSIMultimodalNet(in_channels=c, use_gru=False, num_classes=7),
            "no_attn": lambda c: rrb.CSIMultimodalNet(in_channels=c, use_attn=False, num_classes=7),
            "stride22_gap": lambda c: ria.CSIStride22GAPNet(in_channels=c, num_classes=7),
        }
        for k, fn in comp_builders.items():
            run_variant_10seed("components", k, X_8ch, fn)
        full_accs = [x["acc"] for x in full_ref["per_seed"]]
        results["components_paired_tests"] = {
            k: {
                "delta_vs_full_pp": round(float(np.mean([x["acc"] for x in results["components"][k]["per_seed"]]) - np.mean(full_accs)), 4),
                "p_vs_full": float(stats.ttest_rel([x["acc"] for x in results["components"][k]["per_seed"]], full_accs)[1]),
            }
            for k in comp_builders
        }
        save_json(results)

    # 4. LABEL-SHUFFLE NEGATIVE CONTROL (10-seed)
    if "shuffle" in tasks:
        print("\n=== TASK 4: 10-Seed Label-Shuffle Control ===", flush=True)
        run_variant_10seed("shuffle", "label_shuffle_10seed", X_8ch, lambda c: rrb.CSIMultimodalNet(in_channels=c, num_classes=7), shuffle_train=True)

    # 5. SUBCARRIER K-PARETO (ID K in {1,4,8,16}) & LORO (K in {4,8,16,52}) (10-seed)
    if "subcarrier" in tasks:
        print("\n=== TASK 5: 10-Seed Subcarrier K-Pareto (ID + LORO) ===", flush=True)
        data_dir = args.data_dir
        if not os.path.exists(data_dir) and os.path.exists(os.path.join("..", "data")):
            data_dir = os.path.join("..", "data")
        M_f16, desc, y_sc, part_sc, env_sc = rsp.build_or_load_per_sc_cache(data_dir, args.workers)
        unique_envs = sorted(np.unique(env_sc).tolist())

        # Static subset caches
        X_sub_cache = {("52", "Full52"): rsp.compute_subset_features(M_f16, desc, idx_all, 52, "Full52")}
        for K in [1, 4, 8, 16]:
            for m in ("UniformK", "VarTopK"):
                X_sub_cache[(str(K), m)] = rsp.compute_subset_features(M_f16, desc, idx_all, K, m)

        # In-domain 10-seed K in {1,4,8,16}
        sc_id = results.setdefault("subcarrier_id_10seed", {})
        for K in [1, 4, 8, 16]:
            k_str = str(K)
            sc_id.setdefault(k_str, {})
            for m in ("UniformK", "VarTopK", "LearnedGateK"):
                existing = sc_id[k_str].get(m, {}).get("per_seed", [])
                done = {e["seed"] for e in existing}
                if len(done) == len(SEEDS_10):
                    continue
                per_seed = list(existing)
                for seed in SEEDS_10:
                    if seed in done:
                        continue
                    tr_idx, iv_idx, te_idx = splits[seed]
                    if m == "LearnedGateK":
                        r = rsp._train_selector_core(None, M_f16, desc, y_sc, tr_idx, iv_idx, te_idx, K, seed, device=device, epochs=args.epochs, joint=True)
                    else:
                        Xs = X_sub_cache[(k_str, m)]
                        res = rrb.train_leakage_free(Xs[tr_idx], y_sc[tr_idx], Xs[iv_idx], y_sc[iv_idx], Xs[te_idx], y_sc[te_idx], arch_name="multimodal", seed=seed, epochs=args.epochs, device=device, verbose=False)
                        fr = float(recall_score(res["y_true"], res["y_pred"], labels=[1], average=None, zero_division=0)[0])
                        r = {"acc": res["acc"], "f1": res["f1"], "fall_recall": fr}
                    per_seed.append({"seed": seed, "acc": round(r["acc"] * 100.0, 4), "f1": round(r["f1"] * 100.0, 4), "fall_recall": round(r["fall_recall"] * 100.0, 4)})
                    per_seed.sort(key=lambda x: x["seed"])
                    sc_id[k_str][m] = summarize_runs(per_seed)
                    save_json(results)
                print(f"  [SC-ID K={K:2d} {m:<12s}] {sc_id[k_str][m]['acc_mean']:.2f}% ± {sc_id[k_str][m]['acc_std']:.2f}%", flush=True)

        # 4-fold LORO 10-seed K in {52,4,8,16}
        sc_loro = results.setdefault("subcarrier_loro_10seed", {})
        def run_loro_10(k_str, m):
            sc_loro.setdefault(k_str, {})
            existing = sc_loro[k_str].get(m, {}).get("per_seed", [])
            done = {e["seed"] for e in existing}
            if len(done) == len(SEEDS_10):
                return sc_loro[k_str][m]
            per_seed = list(existing)
            for seed in SEEDS_10:
                if seed in done:
                    continue
                yt_all, yp_all, fold_accs = [], [], []
                for e in unique_envs:
                    te_idx = np.where(env_sc == e)[0]
                    tr_full = np.where(env_sc != e)[0]
                    tr_idx, iv_idx = train_test_split(tr_full, test_size=0.15, stratify=y_sc[tr_full], random_state=seed + int(e))
                    if m == "LearnedGateK":
                        r = rsp._train_selector_core(None, M_f16, desc, y_sc, tr_idx, iv_idx, te_idx, int(k_str), seed, device=device, epochs=args.epochs, joint=True)
                    else:
                        Xs = X_sub_cache[(k_str, m)]
                        res = rrb.train_leakage_free(Xs[tr_idx], y_sc[tr_idx], Xs[iv_idx], y_sc[iv_idx], Xs[te_idx], y_sc[te_idx], arch_name="multimodal", seed=seed, epochs=args.epochs, device=device, verbose=False)
                        r = {"acc": res["acc"], "y_true": res["y_true"], "y_pred": res["y_pred"]}
                    fold_accs.append(round(r["acc"] * 100.0, 2))
                    yt_all.append(r["y_true"])
                    yp_all.append(r["y_pred"])
                yt_p = np.concatenate(yt_all)
                yp_p = np.concatenate(yp_all)
                p_acc = float(accuracy_score(yt_p, yp_p) * 100.0)
                p_f1 = float(f1_score(yt_p, yp_p, average="macro", zero_division=0) * 100.0)
                p_fr = float(recall_score(yt_p, yp_p, labels=[1], average=None, zero_division=0)[0] * 100.0)
                per_seed.append({"seed": seed, "acc": round(p_acc, 4), "f1": round(p_f1, 4), "fall_recall": round(p_fr, 4), "per_room_acc": fold_accs})
                per_seed.sort(key=lambda x: x["seed"])
                sc_loro[k_str][m] = summarize_runs(per_seed)
                save_json(results)
                print(f"  [SC-LORO K={k_str:>2s} {m:<12s} s={seed}] {p_acc:.2f}% | FR={p_fr:.2f}%", flush=True)
            return sc_loro[k_str][m]

        ref52 = run_loro_10("52", "Full52")
        ref52_a = [x["acc"] for x in ref52["per_seed"]]
        for K in [4, 8, 16]:
            ks = str(K)
            eu = run_loro_10(ks, "UniformK")
            ev = run_loro_10(ks, "VarTopK")
            el = run_loro_10(ks, "LearnedGateK")
            au = [x["acc"] for x in eu["per_seed"]]
            av = [x["acc"] for x in ev["per_seed"]]
            al = [x["acc"] for x in el["per_seed"]]
            sc_loro[ks]["paired_comparisons"] = {
                "learned_minus_var_pp": round(float(np.mean(al) - np.mean(av)), 4),
                "learned_vs_var_p": float(stats.ttest_rel(al, av)[1]),
                "learned_minus_uniform_pp": round(float(np.mean(al) - np.mean(au)), 4),
                "learned_vs_uniform_p": float(stats.ttest_rel(al, au)[1]),
                "learned_minus_k52_pp": round(float(np.mean(al) - np.mean(ref52_a)), 4),
                "learned_vs_k52_p": float(stats.ttest_rel(al, ref52_a)[1]),
            }
            save_json(results)

    results["total_runtime_sec"] = round(time.time() - t_global, 1)
    save_json(results)
    print(f"\nALL DONE -> {OUT_JSON} ({results['total_runtime_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
