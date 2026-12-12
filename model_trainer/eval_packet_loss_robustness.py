#!/usr/bin/env python3
"""
Evaluates CSIMultimodalNet robustness to Bernoulli and Gilbert-Elliott burst packet loss
(0%, 2%, 5%, 10%, 15%, 20%) on the untouched Seed 666 test split (N=224 x 3 MC seeds = 672 trials/cell).

Compares:
  1. Naive packet-index stream (no timestamp recovery; edge-pads if surviving < 950 pkts) + Raw-trained model
  2. Polar CFO-invariant 100 Hz timestamp resampling + Raw-trained model
  3. Polar CFO-invariant 100 Hz timestamp resampling + Polar-trained model (leakage-free Seed 666)
"""

import os
import sys
import json
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

# Torch-free worker imports first
from build_audited_cache import (
    discover_csv_samples,
    _parse_csv,
    extract_features_from_iq,
    extract_features_polar_resampled,
    CSI_TIME,
    MAIN_CACHE,
    POLAR_RESAMPLED_CACHE,
)

CKPT_RAW = "./model_out/rigorous_audit/best_audited_seed666.pth"
OUT_JSON = "./model_out/rigorous_audit/packet_loss_robustness.json"
RATES = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
MC_SEEDS = [101, 202, 303]


def _drop_mask(n, rate, mode, rng):
    if rate <= 0.0:
        return np.ones(n, dtype=bool)
    if mode == "bernoulli":
        return rng.random(n) >= rate
    elif mode == "burst":
        # Gilbert-Elliott 2-state Markov chain with E[burst length] = 5 packets (~50 ms)
        p_bg = 0.20
        p_gb = p_bg * rate / max(1.0 - rate, 1e-6)
        keep = np.ones(n, dtype=bool)
        bad = (rng.random() < rate)
        for i in range(n):
            keep[i] = not bad
            if bad:
                if rng.random() < p_bg:
                    bad = False
            else:
                if rng.random() < p_gb:
                    bad = True
        if np.sum(keep) < 120:
            keep[:120] = True
        return keep
    raise ValueError(mode)


def _worker_extract_drop(args):
    idx, path, seed, mode, rate = args
    raw_all, ts_sec = _parse_csv(path)
    rng = np.random.default_rng(seed * 10000 + idx)
    keep = _drop_mask(len(raw_all), rate, mode, rng)
    raw_sub = raw_all[keep]
    ts_sub = ts_sec[keep]

    # 1. Naive packet-index (truncate or repeat last surviving packet to 950)
    if len(raw_sub) >= CSI_TIME:
        arr = raw_sub[:CSI_TIME]
    else:
        pad = np.repeat(raw_sub[-1:], CSI_TIME - len(raw_sub), axis=0)
        arr = np.vstack([raw_sub, pad])
    f_raw = extract_features_from_iq(arr[:, 0::2], arr[:, 1::2], include_controls=False)

    # 2. Polar CFO-invariant 100 Hz timestamp resampling recovery
    f_pol = extract_features_polar_resampled(raw_sub, ts_sub)
    return idx, f_raw, f_pol


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def main():
    import torch
    ckpt = torch.load(CKPT_RAW, map_location="cpu", weights_only=False)
    te_idx = ckpt["test_idx"]
    samples = discover_csv_samples("./ESP-Fi_dataset")
    te_samples = [samples[int(i)] for i in te_idx]

    d11 = np.load(MAIN_CACHE)
    y_all = d11["y"]
    y_te = y_all[te_idx]

    # Train/load clean Seed 666 Polar-trained model if needed (no test leakage)
    from run_rigorous_benchmarks import train_leakage_free, build_model
    from sklearn.model_selection import train_test_split

    # Reconstruct exact Seed 666 split from run_rigorous_benchmarks.py
    idx_all = np.arange(len(y_all))
    trval_idx, te_chk = train_test_split(idx_all, test_size=0.10, random_state=666, stratify=y_all)
    assert np.array_equal(te_chk, te_idx), "Test split mismatch!"
    tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=1666, stratify=y_all[trval_idx])

    ckpt_polar = "./model_out/rigorous_audit/best_polar_seed666.pth"
    model_raw = build_model("multimodal", 8)
    model_raw.load_state_dict(ckpt["model_state_dict"])
    model_raw.eval()

    if os.path.exists(ckpt_polar):
        p_ck = torch.load(ckpt_polar, map_location="cpu", weights_only=False)
        model_polar = build_model("multimodal", 8)
        model_polar.load_state_dict(p_ck["model_state_dict"])
        model_polar.eval()
        print(f"Loaded cached polar model: {ckpt_polar} (0%-drop Acc={p_ck['test_acc']*100:.2f}%)", flush=True)
    else:
        print("Training Seed 666 Polar-resampled model (leakage-free) for recovery baseline...", flush=True)
        Xp = np.load(POLAR_RESAMPLED_CACHE)["X"]
        res_p = train_leakage_free(
            Xp[tr_idx], y_all[tr_idx],
            Xp[iv_idx], y_all[iv_idx],
            Xp[te_idx], y_all[te_idx],
            arch_name="multimodal", seed=666, verbose=False
        )
        model_polar = res_p["model"]
        model_polar.eval()
        torch.save({"model_state_dict": model_polar.state_dict(), "test_acc": res_p["acc"], "test_idx": te_idx}, ckpt_polar)
        print(f"Saved polar model -> {ckpt_polar} (0%-drop Acc={res_p['acc']*100:.2f}%)", flush=True)

    # IMPORTANT: avoid ProcessPoolExecutor after torch import by spawning subprocesses safely via 'spawn'
    import multiprocessing as mp
    ctx = mp.get_context("spawn")

    results = {"rates": RATES, "mc_seeds": MC_SEEDS, "test_n": int(len(y_te)), "modes": {}}
    t_start = time.time()

    for mode in ["bernoulli", "burst"]:
        results["modes"][mode] = {}
        print(f"\n=== Packet Loss Mode: {mode.upper()} ===", flush=True)
        for rate in RATES:
            if rate == 0.0 and mode == "burst":
                results["modes"]["burst"]["0.0"] = results["modes"]["bernoulli"]["0.0"]
                continue

            seeds_to_run = [MC_SEEDS[0]] if rate == 0.0 else MC_SEEDS
            evals = {k: {"yt": [], "yp": [], "accs": [], "f1s": []} for k in ["RawShift_RawModel", "PolarRec_RawModel", "PolarRec_PolarModel"]}

            with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
                for ms in seeds_to_run:
                    tasks = [(i, te_samples[i]["path"], ms, mode, rate) for i in range(len(te_samples))]
                    X_raw_d = np.empty((len(te_samples), 8, 33, 28), dtype=np.float32)
                    X_pol_d = np.empty((len(te_samples), 8, 33, 28), dtype=np.float32)
                    for idx, fr, fp in ex.map(_worker_extract_drop, tasks, chunksize=16):
                        X_raw_d[idx] = fr
                        X_pol_d[idx] = fp

                    with torch.no_grad():
                        p1 = model_raw(torch.from_numpy(X_raw_d)).argmax(1).numpy()
                        p2 = model_raw(torch.from_numpy(X_pol_d)).argmax(1).numpy()
                        p3 = model_polar(torch.from_numpy(X_pol_d)).argmax(1).numpy()

                    for key, pred in [("RawShift_RawModel", p1), ("PolarRec_RawModel", p2), ("PolarRec_PolarModel", p3)]:
                        evals[key]["yt"].append(y_te)
                        evals[key]["yp"].append(pred)
                        evals[key]["accs"].append(float(accuracy_score(y_te, pred)))
                        evals[key]["f1s"].append(float(f1_score(y_te, pred, average="macro", zero_division=0)))

            cell = {}
            line_parts = []
            for key, d_ev in evals.items():
                yt_c = np.concatenate(d_ev["yt"])
                yp_c = np.concatenate(d_ev["yp"])
                k_f = int(np.sum((yt_c == 1) & (yp_c == 1)))
                n_f = int(np.sum(yt_c == 1))
                pred_f = int(np.sum(yp_c == 1))
                acc_m = float(np.mean(d_ev["accs"]))
                acc_sd = float(np.std(d_ev["accs"], ddof=1)) if len(d_ev["accs"]) > 1 else 0.0
                f1_m = float(np.mean(d_ev["f1s"]))
                cell[key] = {
                    "acc_mean": acc_m,
                    "acc_sd": acc_sd,
                    "f1_mean": f1_m,
                    "fall_recall": float(k_f / n_f),
                    "fall_recall_wilson_95": list(wilson_ci(k_f, n_f)),
                    "fall_prec": float(k_f / pred_f) if pred_f > 0 else 0.0,
                }
                line_parts.append(f"{key}: {acc_m*100:.2f}±{acc_sd*100:.2f}% (FR={k_f/n_f*100:.1f}%)")
            results["modes"][mode][str(rate)] = cell
            print(f"  drop={rate*100:4.0f}% | " + " | ".join(line_parts), flush=True)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done in {time.time()-t_start:.1f}s] Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
