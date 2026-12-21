#!/usr/bin/env python3
"""
Fast PC 1 inference-only reviewer quick wins (zero retraining):
  1. Actual delivery-rate evaluation: 55.86 pps (2-board S3 SoftAP), 77.79 pps (20-min router),
     60.0 pps, 80.0 pps, and 100.0 pps (polar 100 Hz recovery vs. naive packet-index shift).
  2. Real router 7.92% burst-loss profile (heavy-tail Gilbert-Elliott matching 20-min router
     endurance: ~7.92% loss, mean burst length = 10 and 20 packets, 3 MC seeds [101, 202, 303]).
  3. Fall-position sensitivity inside the 9.5 s (950-pkt) window: shift each of the 32 real
     Seed-666 fall trials so peak motion energy lands at 15% (early), 50% (center), 85% (late).
  4. 10-seed paired effect sizes (Cohen's d_z) and 95% t-confidence intervals from
     exp_10seed_rocm_suite.json across baselines, channels, components, and LORO subcarrier sweep.
"""

import os
import json
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, recall_score

from build_audited_cache import (
    discover_csv_samples,
    _parse_csv,
    extract_features_from_iq,
    extract_features_polar_resampled,
    CSI_TIME,
    MAIN_CACHE,
)

CKPT_RAW = "./model_out/rigorous_audit/best_audited_seed666.pth"
CKPT_POLAR = "./model_out/rigorous_audit/best_polar_seed666.pth"
SUITE_10S_JSON = "./model_out/rigorous_audit/exp_10seed_rocm_suite.json"
LIVE_LINK_JSON = "./model_out/rigorous_audit/live_link_benchmark.json"
OUT_JSON = "./model_out/rigorous_audit/t5_reviewer_quickwins.json"

DELIVERY_RATES_PPS = [55.86, 60.0, 77.79, 80.0, 100.0]
BURST_LENS = [5, 10, 20]  # mean burst length in packets (at 100 Hz: 50 ms, 100 ms, 200 ms)
MC_SEEDS = [101, 202, 303]
FALL_POSITIONS = [0.15, 0.50, 0.85]
EXPECTED_SEEDS_10 = sorted([42, 123, 666, 777, 999, 101, 202, 303, 404, 505])


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return [round(float(max(0.0, center - half)) * 100.0, 2), round(float(min(1.0, center + half)) * 100.0, 2)]


def _raw_shift_features(raw_sub):
    if len(raw_sub) >= CSI_TIME:
        arr = raw_sub[:CSI_TIME]
    else:
        pad = np.repeat(raw_sub[-1:], CSI_TIME - len(raw_sub), axis=0)
        arr = np.vstack([raw_sub, pad])
    return extract_features_from_iq(arr[:, 0::2], arr[:, 1::2], include_controls=False)


def _worker_rate(args):
    idx, path, target_pps = args
    raw_all, ts_sec = _parse_csv(path)
    if target_pps >= 99.9:
        raw_sub, ts_sub = raw_all, ts_sec
    else:
        t0 = ts_sec[0] if np.isfinite(ts_sec[0]) else 0.0
        dt = np.diff(ts_sec - t0, prepend=0.0)
        dt = np.where((~np.isfinite(dt)) | (dt < 0), 0.01, dt)
        t_mono = np.cumsum(dt) + np.arange(len(dt)) * 1e-6
        dur = float(t_mono[-1])
        step = 1.0 / float(target_pps)
        grid = np.arange(0.0, dur + 1e-9, step)
        keep_idx = np.unique(np.clip(np.searchsorted(t_mono, grid), 0, len(raw_all) - 1))
        raw_sub = raw_all[keep_idx]
        ts_sub = t_mono[keep_idx]
    return idx, _raw_shift_features(raw_sub), extract_features_polar_resampled(raw_sub, ts_sub)


def _ge_burst_mask(n, rate, mean_burst_len, rng):
    p_bg = 1.0 / float(mean_burst_len)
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


def _worker_burst(args):
    idx, path, seed, rate, mean_burst_len = args
    raw_all, ts_sec = _parse_csv(path)
    rng = np.random.default_rng(seed * 10000 + mean_burst_len * 1000 + idx)
    keep = _ge_burst_mask(len(raw_all), rate, mean_burst_len, rng)
    raw_sub = raw_all[keep]
    ts_sub = ts_sec[keep]
    # track longest gap (in packets)
    lost_run = 0
    max_lost = 0
    for k in keep:
        if not k:
            lost_run += 1
            if lost_run > max_lost:
                max_lost = lost_run
        else:
            lost_run = 0
    actual_loss = float(1.0 - np.mean(keep))
    return idx, _raw_shift_features(raw_sub), extract_features_polar_resampled(raw_sub, ts_sub), actual_loss, max_lost


def _worker_fall_shift(args):
    idx, path, target_frac = args
    raw_all, ts_sec = _parse_csv(path)
    arr = raw_all[:CSI_TIME]
    if len(arr) < CSI_TIME:
        arr = np.vstack([arr, np.repeat(arr[-1:], CSI_TIME - len(arr), axis=0)])
    ts = ts_sec[:CSI_TIME]
    if len(ts) < CSI_TIME:
        last_t = float(ts[-1]) if len(ts) > 0 and np.isfinite(ts[-1]) else 0.0
        ts = np.concatenate([ts, last_t + 0.01 * np.arange(1, CSI_TIME - len(ts) + 1)])

    if target_frac is not None:
        imag = arr[:, 0::2].astype(np.float32)
        real = arr[:, 1::2].astype(np.float32)
        amp = np.sqrt(real ** 2 + imag ** 2)
        # smoothed temporal derivative energy to locate peak fall motion frame
        d_amp = np.mean(np.abs(np.diff(amp, axis=0, prepend=amp[:1])), axis=1)
        win = 32
        kernel = np.ones(win, dtype=np.float32) / win
        env = np.convolve(d_amp, kernel, mode="same")
        peak_t = int(np.argmax(env))
        desired_t = int(round(target_frac * (CSI_TIME - 1)))
        shift = desired_t - peak_t
        arr = np.roll(arr, shift, axis=0)
        # Keep monotonic uniform 10 ms timestamps after rolling so polar resampler doesn't scramble
        ts = np.arange(CSI_TIME, dtype=np.float64) * 0.01
    return idx, extract_features_from_iq(arr[:, 0::2], arr[:, 1::2], include_controls=False), extract_features_polar_resampled(arr, ts)


def compute_10seed_effect_sizes():
    with open(SUITE_10S_JSON) as f:
        d = json.load(f)

    def extract_acc(entry):
        recs = sorted(entry["per_seed"], key=lambda r: r["seed"])
        assert [r["seed"] for r in recs] == EXPECTED_SEEDS_10
        arr = np.array([r["acc"] for r in recs], dtype=float)
        return arr * (100.0 if arr.max() <= 1.0 else 1.0)

    def pair_stats(a, b):
        diff = a - b
        n = len(diff)
        mean_d = float(np.mean(diff))
        sd_d = float(np.std(diff, ddof=1))
        dz = float(mean_d / sd_d) if sd_d > 0 else 0.0
        t_stat, p_t = stats.ttest_rel(a, b)
        p_w = 1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(diff)[1])
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        se = sd_d / np.sqrt(n)
        return {
            "n_seeds": n,
            "delta_pp": round(mean_d, 3),
            "sd_diff_pp": round(sd_d, 3),
            "ci95_pp": [round(mean_d - t_crit * se, 3), round(mean_d + t_crit * se, 3)],
            "cohens_dz": round(dz, 3),
            "t_stat": round(float(t_stat), 4),
            "p_raw": float(p_t),
            "p_wilcox": p_w,
        }

    def holm_list(items):
        pvals = [x[1]["p_raw"] for x in items]
        m = len(pvals)
        order = np.argsort(pvals)
        adj = np.empty(m)
        rmax = 0.0
        for rank, idx in enumerate(order):
            rmax = max(rmax, min(1.0, pvals[idx] * (m - rank)))
            adj[idx] = rmax
        out = {}
        for (name, st), ph in zip(items, adj):
            st["p_holm"] = float(ph)
            out[name] = st
        return out

    full = extract_acc(d["baselines"]["Full_157K"])
    amp = extract_acc(d["baselines"]["MatchedAmp_157K"])

    base_items = [(f"Full_157K_vs_{k}", pair_stats(full, extract_acc(v))) for k, v in d["baselines"].items() if k != "Full_157K"]
    ch_full_items = [(f"{k}_vs_Full_157K", pair_stats(extract_acc(v), full)) for k, v in d["channels"].items()]
    ch_amp_items = [(f"{k}_vs_MatchedAmp_157K", pair_stats(extract_acc(v), amp)) for k, v in d["channels"].items()]
    comp_items = [(f"{k}_vs_Full_157K", pair_stats(extract_acc(v), full)) for k, v in d["components"].items()]

    f52 = extract_acc(d["subcarrier_loro_10seed"]["52"]["Full52"])
    loro_items = []
    for K in ["4", "8", "16"]:
        lg = extract_acc(d["subcarrier_loro_10seed"][K]["LearnedGateK"])
        for ref_name in ["VarTopK", "UniformK"]:
            loro_items.append((f"K{K}_Learned_vs_{ref_name}", pair_stats(lg, extract_acc(d["subcarrier_loro_10seed"][K][ref_name]))))
        loro_items.append((f"K{K}_Learned_vs_Full52", pair_stats(lg, f52)))

    return {
        "baselines_holm_m5": holm_list(base_items),
        "channels_vs_full_holm_m5": holm_list(ch_full_items),
        "channels_vs_amp_holm_m5": holm_list(ch_amp_items),
        "components_vs_full_holm_m5": holm_list(comp_items),
        "subcarrier_loro_holm_m9": holm_list(loro_items),
        "pairwise_extra": {
            "Full_SanConj_vs_Amp_AllDop": pair_stats(extract_acc(d["channels"]["Full_SanConj"]), extract_acc(d["channels"]["Amp_AllDop"])),
            "Amp_SanPhase_vs_Amp_RawPhase": pair_stats(extract_acc(d["channels"]["Amp_SanPhase"]), extract_acc(d["channels"]["Amp_RawPhase"])),
        },
    }


def main():
    import torch
    from run_rigorous_benchmarks import build_model

    t0 = time.time()
    ck_raw = torch.load(CKPT_RAW, map_location="cpu", weights_only=False)
    ck_pol = torch.load(CKPT_POLAR, map_location="cpu", weights_only=False)
    te_idx = ck_raw["test_idx"]
    samples = discover_csv_samples("./ESP-Fi_dataset")
    te_samples = [samples[int(i)] for i in te_idx]
    y_te = np.load(MAIN_CACHE)["y"][te_idx]
    fall_mask = (y_te == 1)
    n_falls = int(np.sum(fall_mask))

    model_raw = build_model("multimodal", 8)
    model_raw.load_state_dict(ck_raw["model_state_dict"])
    model_raw.eval()

    model_pol = build_model("multimodal", 8)
    model_pol.load_state_dict(ck_pol["model_state_dict"])
    model_pol.eval()

    with open(LIVE_LINK_JSON) as f:
        router_end = json.load(f)["sweeps"]["endurance_20min_100pps"]
    router_loss_rate = float(router_end["udp_loss_pct"]) / 100.0

    ctx = mp.get_context("spawn")
    out = {
        "test_n": int(len(y_te)),
        "n_falls": n_falls,
        "router_endurance_ref": {
            "udp_loss_pct": router_end["udp_loss_pct"],
            "udp_rx_pps": router_end["udp_rx_pps"],
            "pc_rx_pps": router_end["pc_rx_pps"],
            "udp_gaps": router_end["udp_gaps"],
            "udp_max_dt_ms": router_end["udp_max_dt_ms"],
        },
        "actual_delivery_rates": {},
        "router_burst_loss": {},
        "fall_position_sensitivity": {},
    }

    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
        # 1. Actual delivery-rate sweep (down to 55.86 pps SoftAP & 77.79 pps Router)
        print("=== 1. ACTUAL DELIVERY-RATE SWEEP ===", flush=True)
        for pps in DELIVERY_RATES_PPS:
            tasks = [(i, te_samples[i]["path"], pps) for i in range(len(te_samples))]
            X_raw = np.empty((len(te_samples), 8, 33, 28), dtype=np.float32)
            X_pol = np.empty((len(te_samples), 8, 33, 28), dtype=np.float32)
            for idx, fr, fp in ex.map(_worker_rate, tasks, chunksize=16):
                X_raw[idx] = fr
                X_pol[idx] = fp
            with torch.no_grad():
                p_raw = model_raw(torch.from_numpy(X_raw)).argmax(1).numpy()
                p_pol_r = model_raw(torch.from_numpy(X_pol)).argmax(1).numpy()
                p_pol = model_pol(torch.from_numpy(X_pol)).argmax(1).numpy()
            cell = {}
            for name, pred in [("RawShift_RawModel", p_raw), ("PolarRec_RawModel", p_pol_r), ("PolarRec_PolarModel", p_pol)]:
                k_f = int(np.sum((y_te == 1) & (pred == 1)))
                cell[name] = {
                    "acc": round(float(accuracy_score(y_te, pred)) * 100.0, 2),
                    "f1": round(float(f1_score(y_te, pred, average="macro", zero_division=0)) * 100.0, 2),
                    "fall_recall": round(float(k_f / n_falls) * 100.0, 2),
                    "fall_recall_wilson_95": wilson_ci(k_f, n_falls),
                }
            out["actual_delivery_rates"][f"{pps:.2f}"] = cell
            print(f"  {pps:6.2f} pps | RawShift: {cell['RawShift_RawModel']['acc']:5.2f}% (FR {cell['RawShift_RawModel']['fall_recall']:5.1f}%) | "
                  f"Polar(Raw): {cell['PolarRec_RawModel']['acc']:5.2f}% (FR {cell['PolarRec_RawModel']['fall_recall']:5.1f}%) | "
                  f"Polar(Pol): {cell['PolarRec_PolarModel']['acc']:5.2f}% (FR {cell['PolarRec_PolarModel']['fall_recall']:5.1f}%)", flush=True)

        # 2. Router 7.92% heavy-tail burst-loss profile
        print(f"\n=== 2. ROUTER BURST-LOSS PROFILE (target={router_loss_rate*100:.2f}%) ===", flush=True)
        for bl in BURST_LENS:
            evals = {k: {"yt": [], "yp": [], "accs": [], "f1s": []} for k in ["RawShift_RawModel", "PolarRec_PolarModel"]}
            losses, max_gaps = [], []
            for ms in MC_SEEDS:
                tasks = [(i, te_samples[i]["path"], ms, router_loss_rate, bl) for i in range(len(te_samples))]
                X_raw = np.empty((len(te_samples), 8, 33, 28), dtype=np.float32)
                X_pol = np.empty((len(te_samples), 8, 33, 28), dtype=np.float32)
                for idx, fr, fp, aloss, mg in ex.map(_worker_burst, tasks, chunksize=16):
                    X_raw[idx] = fr
                    X_pol[idx] = fp
                    losses.append(aloss)
                    max_gaps.append(mg)
                with torch.no_grad():
                    p1 = model_raw(torch.from_numpy(X_raw)).argmax(1).numpy()
                    p3 = model_pol(torch.from_numpy(X_pol)).argmax(1).numpy()
                for key, pred in [("RawShift_RawModel", p1), ("PolarRec_PolarModel", p3)]:
                    evals[key]["yt"].append(y_te)
                    evals[key]["yp"].append(pred)
                    evals[key]["accs"].append(float(accuracy_score(y_te, pred)) * 100.0)
                    evals[key]["f1s"].append(float(f1_score(y_te, pred, average="macro", zero_division=0)) * 100.0)
            cell = {
                "mean_burst_pkts": bl,
                "actual_loss_pct": round(float(np.mean(losses)) * 100.0, 2),
                "max_gap_pkts_observed": int(np.max(max_gaps)),
                "p95_max_gap_pkts": round(float(np.percentile(max_gaps, 95)), 1),
            }
            for key, ev in evals.items():
                yt_c = np.concatenate(ev["yt"])
                yp_c = np.concatenate(ev["yp"])
                kf = int(np.sum((yt_c == 1) & (yp_c == 1)))
                nf = int(np.sum(yt_c == 1))
                cell[key] = {
                    "acc_mean": round(float(np.mean(ev["accs"])), 2),
                    "acc_std": round(float(np.std(ev["accs"], ddof=1)), 2),
                    "f1_mean": round(float(np.mean(ev["f1s"])), 2),
                    "fall_recall": round(float(kf / nf) * 100.0, 2),
                    "fall_recall_wilson_95": wilson_ci(kf, nf),
                }
            out["router_burst_loss"][f"burst_len_{bl}"] = cell
            print(f"  E[burst]={bl:2d} pkts (obs loss {cell['actual_loss_pct']:.2f}%, max gap {cell['max_gap_pkts_observed']} pkts) | "
                  f"RawShift: {cell['RawShift_RawModel']['acc_mean']:.2f}% (FR {cell['RawShift_RawModel']['fall_recall']:.1f}%) | "
                  f"Polar: {cell['PolarRec_PolarModel']['acc_mean']:.2f}% (FR {cell['PolarRec_PolarModel']['fall_recall']:.1f}%)", flush=True)

        # 3. Fall-position sensitivity inside the 9.5 s window (32 real fall trials)
        print("\n=== 3. FALL-POSITION SENSITIVITY (32 fall trials) ===", flush=True)
        fall_indices = np.where(fall_mask)[0]
        for label, frac in [("unshifted", None), ("early_15pct", 0.15), ("center_50pct", 0.50), ("late_85pct", 0.85)]:
            tasks = [(k, te_samples[int(fi)]["path"], frac) for k, fi in enumerate(fall_indices)]
            X_raw = np.empty((len(fall_indices), 8, 33, 28), dtype=np.float32)
            X_pol = np.empty((len(fall_indices), 8, 33, 28), dtype=np.float32)
            for k, fr, fp in ex.map(_worker_fall_shift, tasks, chunksize=8):
                X_raw[k] = fr
                X_pol[k] = fp
            with torch.no_grad():
                p_raw = model_raw(torch.from_numpy(X_raw)).argmax(1).numpy()
                p_pol = model_pol(torch.from_numpy(X_pol)).argmax(1).numpy()
            k_raw = int(np.sum(p_raw == 1))
            k_pol = int(np.sum(p_pol == 1))
            out["fall_position_sensitivity"][label] = {
                "target_frac": frac,
                "RawModel": {"hits": k_raw, "n": n_falls, "recall": round(k_raw / n_falls * 100.0, 2), "wilson_95": wilson_ci(k_raw, n_falls)},
                "PolarModel": {"hits": k_pol, "n": n_falls, "recall": round(k_pol / n_falls * 100.0, 2), "wilson_95": wilson_ci(k_pol, n_falls)},
            }
            print(f"  {label:12s} | RawModel: {k_raw}/{n_falls} ({k_raw/n_falls*100:.2f}%, CI {wilson_ci(k_raw, n_falls)}) | "
                  f"PolarModel: {k_pol}/{n_falls} ({k_pol/n_falls*100:.2f}%, CI {wilson_ci(k_pol, n_falls)})", flush=True)

    # 4. 10-seed Cohen's d_z & 95% CIs
    print("\n=== 4. 10-SEED EFFECT SIZES (COHEN'S d_z) & 95% CIs ===", flush=True)
    out["effect_sizes_10seed"] = compute_10seed_effect_sizes()
    for fam in ["baselines_holm_m5", "channels_vs_full_holm_m5", "components_vs_full_holm_m5", "subcarrier_loro_holm_m9"]:
        print(f"  [{fam}]")
        for k, v in out["effect_sizes_10seed"][fam].items():
            print(f"    {k:34s}: Δ={v['delta_pp']:+6.2f} pp {v['ci95_pp']} | d_z={v['cohens_dz']:+5.2f} | p_holm={v['p_holm']:.4g}")

    out["runtime_sec"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done in {out['runtime_sec']}s] Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
