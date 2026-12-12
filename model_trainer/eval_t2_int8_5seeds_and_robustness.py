#!/usr/bin/env python3
"""
Tier 2.1, Tier 2.2, and Tier 3.3 Comprehensive Evaluation Suite:
  - T2.1: INT8 Quantization over all 5 seeds (42, 123, 666, 777, 999)
          Comparing PyTorch FP32, PyTorch Dynamic INT8, C FP32, and C INT8 (per-channel).
  - T2.2: Extended Offline Robustness on Seed 666 untouched test split (N=224 x 3 MC seeds):
          (a) Timing jitter: sigma_dt in {0, 5, 10, 15, 20} ms
          (b) Sampling-rate mismatch: {80, 90, 100, 110, 120} Hz
          (c) Window time shifts: {-1.5, -1.0, -0.5, 0.0, +0.5, +1.0, +1.5} s
          Comparing Naive Packet-Index (RawModel) vs Polar 100 Hz Timestamp Resampling (PolarModel).
  - T3.3: Quick Unsupervised Adaptive BatchNorm (AdaBN) on 4-fold LORO.
"""

import os
import sys
import copy
import json
import time
import shutil
import ctypes
import tempfile
import subprocess
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binomtest, ttest_rel
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

import torch
import torch.nn as nn

from build_audited_cache import (
    discover_csv_samples,
    _parse_csv,
    extract_features_from_iq,
    extract_features_polar_resampled,
    CSI_TIME,
    MAIN_CACHE,
    POLAR_RESAMPLED_CACHE,
)
from run_rigorous_benchmarks import (
    SEEDS,
    OUT_DIR,
    train_leakage_free,
    build_model,
    wilson_ci,
    set_seed,
    SEBlock,
    ResConvBlock,
)

sys.path.insert(0, os.path.abspath("../model-compressor"))
from export_c_model import export_header

MC_SEEDS = [101, 202, 303]
JITTER_MS_LIST = [0.0, 5.0, 10.0, 15.0, 20.0]
RATE_HZ_LIST = [80.0, 90.0, 100.0, 110.0, 120.0]
SHIFT_S_LIST = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]


def _eval_preds(y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f_rec = float(recall_score(y_true == 1, y_pred == 1, zero_division=0))
    f_prec = float(precision_score(y_true == 1, y_pred == 1, zero_division=0))
    n_fall = int(np.sum(y_true == 1))
    tp_fall = int(np.sum((y_true == 1) & (y_pred == 1)))
    lo, hi = wilson_ci(tp_fall, n_fall)
    return {
        "acc": acc,
        "f1": f1,
        "fall_recall": f_rec,
        "fall_prec": f_prec,
        "fall_tp": tp_fall,
        "fall_n": n_fall,
        "fall_recall_ci95": [lo, hi],
    }


def _compile_and_eval_c(ckpt_path, X_te):
    """Export checkpoint to temporary C header, compile csi_net_infer.c, run FP32 & INT8."""
    tmp_dir = tempfile.mkdtemp(prefix="csi_c_eval_")
    try:
        hdr_path = os.path.join(tmp_dir, "csi_net_weights.h")
        export_header(ckpt_path, hdr_path)
        shutil.copy("../model-compressor/csi_net_infer.h", os.path.join(tmp_dir, "csi_net_infer.h"))
        shutil.copy("../model-compressor/csi_net_infer.c", os.path.join(tmp_dir, "csi_net_infer.c"))
        so_path = os.path.join(tmp_dir, "libcsi.so")
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", os.path.join(tmp_dir, "csi_net_infer.c"), "-I", tmp_dir, "-lm", "-o", so_path],
            check=True,
        )
        lib = ctypes.CDLL(so_path)
        f32_p = ctypes.POINTER(ctypes.c_float)
        lib.csi_net_forward_fp32.argtypes = [f32_p, f32_p]
        lib.csi_net_forward_int8.argtypes = [f32_p, f32_p]

        n = len(X_te)
        preds_f32 = np.zeros(n, dtype=np.int64)
        preds_i8 = np.zeros(n, dtype=np.int64)
        max_diffs = []
        logits_f32 = (ctypes.c_float * 7)()
        logits_i8 = (ctypes.c_float * 7)()

        for i in range(n):
            x_c = np.ascontiguousarray(X_te[i], dtype=np.float32)
            xp = x_c.ctypes.data_as(f32_p)
            lib.csi_net_forward_fp32(xp, logits_f32)
            lib.csi_net_forward_int8(xp, logits_i8)
            lf = np.array(logits_f32[:], dtype=np.float32)
            li = np.array(logits_i8[:], dtype=np.float32)
            preds_f32[i] = int(np.argmax(lf))
            preds_i8[i] = int(np.argmax(li))
            max_diffs.append(float(np.max(np.abs(lf - li))))
        return preds_f32, preds_i8, float(np.mean(max_diffs)), float(np.max(max_diffs))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_t2_1_int8_5seeds(X8, y):
    print("\n" + "=" * 72)
    print("TIER 2.1: INT8 QUANTIZATION OVER ALL 5 SEEDS (PyTorch + C Per-Channel)")
    print("=" * 72)
    per_seed = []
    idx_all = np.arange(len(y))
    pooled_y = []
    pooled_pt_f32, pooled_pt_i8, pooled_c_f32, pooled_c_i8 = [], [], [], []

    for seed in SEEDS:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=seed + 1000, stratify=y[trval_idx])
        ckpt_path = os.path.join(OUT_DIR, f"best_audited_seed{seed}.pth")

        if os.path.exists(ckpt_path):
            print(f"  [Seed {seed}] Loading existing checkpoint {ckpt_path}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = build_model("multimodal", 8)
            model.load_state_dict(ck["model_state_dict"])
            model.eval()
        else:
            print(f"  [Seed {seed}] Training leakage-free CSIMultimodalNet...")
            t0 = time.time()
            res = train_leakage_free(
                X8[tr_idx], y[tr_idx], X8[iv_idx], y[iv_idx], X8[te_idx], y[te_idx],
                arch_name="multimodal", seed=seed
            )
            model = res["model"].eval()
            torch.save({
                "model_state_dict": model.state_dict(),
                "seed": seed,
                "test_idx": te_idx,
                "acc": res["acc"],
            }, ckpt_path)
            print(f"    Trained in {time.time() - t0:.1f}s | FP32 acc={res['acc']*100:.2f}%")

        X_te = X8[te_idx].astype(np.float32)
        y_te = y[te_idx]

        # PyTorch FP32
        with torch.no_grad():
            pt_f32_preds = model(torch.from_numpy(X_te)).argmax(dim=1).numpy()

        # PyTorch Dynamic INT8 (Linear + GRU)
        q_model = torch.quantization.quantize_dynamic(
            copy.deepcopy(model), {nn.Linear, nn.GRU}, dtype=torch.qint8
        )
        with torch.no_grad():
            pt_i8_preds = q_model(torch.from_numpy(X_te)).argmax(dim=1).numpy()

        # C FP32 & C INT8 (per-channel Conv + GRU + Linear)
        c_f32_preds, c_i8_preds, mean_diff, max_diff = _compile_and_eval_c(ckpt_path, X_te)

        m_pt_f32 = _eval_preds(y_te, pt_f32_preds)
        m_pt_i8 = _eval_preds(y_te, pt_i8_preds)
        m_c_f32 = _eval_preds(y_te, c_f32_preds)
        m_c_i8 = _eval_preds(y_te, c_i8_preds)
        agree_c = float(np.mean(c_f32_preds == c_i8_preds))
        agree_pt_c = float(np.mean(pt_f32_preds == c_i8_preds))

        print(
            f"  Seed {seed}: PT-FP32={m_pt_f32['acc']*100:.2f}% (FR={m_pt_f32['fall_recall']*100:.1f}%) | "
            f"PT-DynINT8={m_pt_i8['acc']*100:.2f}% (FR={m_pt_i8['fall_recall']*100:.1f}%) | "
            f"C-FP32={m_c_f32['acc']*100:.2f}% | C-INT8={m_c_i8['acc']*100:.2f}% (FR={m_c_i8['fall_recall']*100:.1f}%, agree={agree_c*100:.2f}%)"
        )

        per_seed.append({
            "seed": seed,
            "pt_fp32": m_pt_f32,
            "pt_dyn_int8": m_pt_i8,
            "c_fp32": m_c_f32,
            "c_int8": m_c_i8,
            "c_fp32_vs_c_int8_agreement": agree_c,
            "pt_fp32_vs_c_int8_agreement": agree_pt_c,
            "c_fp32_vs_c_int8_mean_max_logit_diff": mean_diff,
            "c_fp32_vs_c_int8_worst_max_logit_diff": max_diff,
        })
        pooled_y.append(y_te)
        pooled_pt_f32.append(pt_f32_preds)
        pooled_pt_i8.append(pt_i8_preds)
        pooled_c_f32.append(c_f32_preds)
        pooled_c_i8.append(c_i8_preds)

    def _agg(key):
        accs = [r[key]["acc"] for r in per_seed]
        f1s = [r[key]["f1"] for r in per_seed]
        frs = [r[key]["fall_recall"] for r in per_seed]
        fps = [r[key]["fall_prec"] for r in per_seed]
        return {
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "fall_recall_mean": float(np.mean(frs)),
            "fall_recall_std": float(np.std(frs, ddof=1)),
            "fall_prec_mean": float(np.mean(fps)),
            "fall_prec_std": float(np.std(fps, ddof=1)),
        }

    py = np.concatenate(pooled_y)
    pc_f32 = np.concatenate(pooled_c_f32)
    pc_i8 = np.concatenate(pooled_c_i8)
    n_dis = int(np.sum(pc_f32 != pc_i8))
    b = int(np.sum((pc_f32 == py) & (pc_i8 != py)))
    c = int(np.sum((pc_f32 != py) & (pc_i8 == py)))
    mcnemar_p = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0

    summary = {
        "pt_fp32": _agg("pt_fp32"),
        "pt_dyn_int8": _agg("pt_dyn_int8"),
        "c_fp32": _agg("c_fp32"),
        "c_int8": _agg("c_int8"),
        "pooled_n": int(len(py)),
        "pooled_c_fp32_vs_c_int8_agreement": float(np.mean(pc_f32 == pc_i8)),
        "pooled_c_fp32_vs_c_int8_disagreements": n_dis,
        "pooled_mcnemar_b_fp32_only": b,
        "pooled_mcnemar_c_int8_only": c,
        "pooled_mcnemar_p": mcnemar_p,
        "pooled_c_int8_fall_metrics": _eval_preds(py, pc_i8),
    }

    out = {"per_seed": per_seed, "summary": summary}
    out_path = os.path.join(OUT_DIR, "t2_int8_5seeds.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved T2.1 -> {out_path}")
    print(
        f"  SUMMARY (5-seed): PT-FP32={summary['pt_fp32']['acc_mean']*100:.2f}±{summary['pt_fp32']['acc_std']*100:.2f}% | "
        f"C-INT8={summary['c_int8']['acc_mean']*100:.2f}±{summary['c_int8']['acc_std']*100:.2f}% | "
        f"FallRec={summary['c_int8']['fall_recall_mean']*100:.2f}±{summary['c_int8']['fall_recall_std']*100:.2f}% | "
        f"Pooled agree={summary['pooled_c_fp32_vs_c_int8_agreement']*100:.2f}% (McNemar p={mcnemar_p:.4f})"
    )
    return out


# ============================================================
# TIER 2.2: EXTENDED ROBUSTNESS WORKERS
# ============================================================

def _clean_rel_timestamps(ts_sec):
    """Convert raw microcontroller timestamps to zero-based monotonic seconds."""
    ts = ts_sec.astype(np.float64)
    t_rel = ts - ts[0]
    dt = np.diff(t_rel, prepend=0.0)
    dt = np.where((dt < 0.0) | (dt > 1.0) | (~np.isfinite(dt)), 0.01, dt)
    return np.cumsum(dt) + np.arange(len(dt)) * 1e-6


def _polar_resample_raw_iq(raw_all, t_mono, target_times):
    """Interpolate CFO-sanitized complex CSI (52 subcarriers) onto target_times."""
    # ESP-Fi raw CSV alternates [Im, Re] per subcarrier: 0::2 = Im, 1::2 = Re
    im = raw_all[:, 0::2].astype(np.float64)
    re = raw_all[:, 1::2].astype(np.float64)
    amp = np.sqrt(re * re + im * im)
    # Remove per-packet CFO/SFO linear phase across subcarriers (axis=1) BEFORE time interp
    ph_unw = np.unwrap(np.angle(re + 1j * im), axis=1)
    k = np.arange(52, dtype=np.float64) - 25.5
    slope = np.sum(k * (ph_unw - ph_unw.mean(axis=1, keepdims=True)), axis=1, keepdims=True) / np.sum(k * k)
    ph_san = ph_unw - (slope * k + ph_unw.mean(axis=1, keepdims=True))

    T_out = len(target_times)
    amp_out = np.empty((T_out, 52), dtype=np.float64)
    ph_out = np.empty((T_out, 52), dtype=np.float64)
    for s in range(52):
        amp_out[:, s] = np.interp(target_times, t_mono, amp[:, s])
        ph_out[:, s] = np.interp(target_times, t_mono, ph_san[:, s])
    Z_out = amp_out * np.exp(1j * ph_out)
    out_raw = np.empty((T_out, 104), dtype=np.float32)
    out_raw[:, 0::2] = np.imag(Z_out).astype(np.float32)
    out_raw[:, 1::2] = np.real(Z_out).astype(np.float32)
    return out_raw


def _worker_jitter(args):
    idx, path, seed, sigma_ms = args
    raw_all, ts_sec = _parse_csv(path)
    rng = np.random.default_rng(seed * 10000 + idx)
    if sigma_ms > 0.0:
        t_jit = ts_sec + rng.normal(0.0, sigma_ms * 1e-3, size=len(ts_sec))
        order = np.argsort(t_jit, kind="mergesort")
        raw_j = raw_all[order]
        ts_j = t_jit[order]
        ts_j = ts_j - ts_j[0]
    else:
        raw_j = raw_all
        ts_j = ts_sec

    if len(raw_j) >= CSI_TIME:
        arr = raw_j[:CSI_TIME]
    else:
        pad = np.repeat(raw_j[-1:], CSI_TIME - len(raw_j), axis=0)
        arr = np.vstack([raw_j, pad])
    f_raw = extract_features_from_iq(arr[:, 0::2], arr[:, 1::2], include_controls=False)
    f_pol = extract_features_polar_resampled(raw_j, ts_j)
    return idx, f_raw, f_pol


def _worker_rate(args):
    idx, path, rate_hz = args
    raw_all, ts_sec = _parse_csv(path)
    t_mono = _clean_rel_timestamps(ts_sec)
    t_end = min(float(t_mono[-1]), 15.0)
    # Simulate transmitter running at `rate_hz` pps over the physical capture duration
    dt = 1.0 / rate_hz
    t_tx = np.arange(0.0, t_end + 1e-9, dt)
    if len(t_tx) < 120:
        t_tx = np.linspace(0.0, t_end, 120)
    raw_tx = _polar_resample_raw_iq(raw_all, t_mono, t_tx)

    # Naive packet-index stream takes first 950 packets (or pads)
    if len(raw_tx) >= CSI_TIME:
        arr = raw_tx[:CSI_TIME]
    else:
        pad = np.repeat(raw_tx[-1:], CSI_TIME - len(raw_tx), axis=0)
        arr = np.vstack([raw_tx, pad])
    f_raw = extract_features_from_iq(arr[:, 0::2], arr[:, 1::2], include_controls=False)
    # Polar timestamp recovery resamples from `t_tx` back onto canonical 100 Hz grid
    f_pol = extract_features_polar_resampled(raw_tx, t_tx)
    return idx, f_raw, f_pol


def _worker_shift(args):
    idx, path, shift_s = args
    raw_all, ts_sec = _parse_csv(path)
    t_mono = _clean_rel_timestamps(ts_sec)
    # Shift window by shift_s seconds:
    # shift_s > 0: drop early packets (start later), edge-pad end
    # shift_s < 0: prepend edge-padded packets (start earlier), truncate end
    if shift_s == 0.0:
        raw_s, ts_s = raw_all, t_mono
    elif shift_s > 0.0:
        mask = t_mono >= shift_s
        if np.sum(mask) < 120:
            raw_s = raw_all[-120:]
            ts_s = t_mono[-120:] - t_mono[-120]
        else:
            raw_s = raw_all[mask]
            ts_s = t_mono[mask] - t_mono[mask][0]
    else:
        # Prepend |shift_s| seconds at 100 Hz using first packet (simulating pre-activity idle buffer)
        n_pre = int(round(abs(shift_s) * 100.0))
        t_pre = np.arange(n_pre, dtype=np.float64) * 0.01
        raw_pre = np.repeat(raw_all[:1], n_pre, axis=0)
        raw_s = np.vstack([raw_pre, raw_all])
        ts_s = np.concatenate([t_pre, t_mono + abs(shift_s)])

    if len(raw_s) >= CSI_TIME:
        arr = raw_s[:CSI_TIME]
    else:
        pad = np.repeat(raw_s[-1:], CSI_TIME - len(raw_s), axis=0)
        arr = np.vstack([raw_s, pad])
    f_raw = extract_features_from_iq(arr[:, 0::2], arr[:, 1::2], include_controls=False)
    f_pol = extract_features_polar_resampled(raw_s, ts_s)
    return idx, f_raw, f_pol


def _predict_batch(model, X_np):
    with torch.no_grad():
        return model(torch.from_numpy(X_np.astype(np.float32))).argmax(dim=1).numpy()


def run_t2_2_extended_robustness():
    print("\n" + "=" * 72)
    print("TIER 2.2: EXTENDED ROBUSTNESS (JITTER, RATE MISMATCH, WINDOW SHIFTS)")
    print("=" * 72)
    ckpt_raw = os.path.join(OUT_DIR, "best_audited_seed666.pth")
    ckpt_pol = os.path.join(OUT_DIR, "best_polar_seed666.pth")

    ck_r = torch.load(ckpt_raw, map_location="cpu", weights_only=False)
    te_idx = ck_r["test_idx"]
    samples = discover_csv_samples("./ESP-Fi_dataset")
    te_samples = [samples[int(i)] for i in te_idx]
    d11 = np.load(MAIN_CACHE)
    y_te = d11["y"][te_idx]

    model_raw = build_model("multimodal", 8)
    model_raw.load_state_dict(ck_r["model_state_dict"])
    model_raw.eval()

    ck_p = torch.load(ckpt_pol, map_location="cpu", weights_only=False)
    model_pol = build_model("multimodal", 8)
    model_pol.load_state_dict(ck_p["model_state_dict"])
    model_pol.eval()

    out_path = os.path.join(OUT_DIR, "t2_extended_robustness.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {"jitter": [], "rate_mismatch": [], "window_shift": []}
    n_workers = 2

    # (a) Timing jitter (3 MC seeds for sigma > 0, 1 for sigma == 0)
    if len(results.get("jitter", [])) < len(JITTER_MS_LIST):
        results["jitter"] = []
        print("\n  [2.2a] Timing Jitter (sigma_dt in 0..20 ms):", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for sigma_ms in JITTER_MS_LIST:
                seeds = [MC_SEEDS[0]] if sigma_ms == 0.0 else MC_SEEDS
                r_accs, p_accs, r_frs, p_frs = [], [], [], []
                for mcs in seeds:
                    tasks = [(i, te_samples[i]["path"], mcs, sigma_ms) for i in range(len(te_samples))]
                    out_list = list(ex.map(_worker_jitter, tasks))
                    X_r = np.stack([o[1] for o in out_list], axis=0)
                    X_p = np.stack([o[2] for o in out_list], axis=0)
                    pr = _predict_batch(model_raw, X_r)
                    pp = _predict_batch(model_pol, X_p)
                    mr = _eval_preds(y_te, pr)
                    mp = _eval_preds(y_te, pp)
                    r_accs.append(mr["acc"]); p_accs.append(mp["acc"])
                    r_frs.append(mr["fall_recall"]); p_frs.append(mp["fall_recall"])
                rec = {
                    "sigma_ms": sigma_ms,
                    "raw_model_acc_mean": float(np.mean(r_accs)),
                    "raw_model_acc_std": float(np.std(r_accs, ddof=1)) if len(r_accs) > 1 else 0.0,
                    "raw_model_fall_recall_mean": float(np.mean(r_frs)),
                    "polar_model_acc_mean": float(np.mean(p_accs)),
                    "polar_model_acc_std": float(np.std(p_accs, ddof=1)) if len(p_accs) > 1 else 0.0,
                    "polar_model_fall_recall_mean": float(np.mean(p_frs)),
                }
                results["jitter"].append(rec)
                print(
                    f"    sigma={sigma_ms:4.1f} ms | RawModel={rec['raw_model_acc_mean']*100:.2f}% (FR={rec['raw_model_fall_recall_mean']*100:.1f}%) | "
                    f"PolarModel={rec['polar_model_acc_mean']*100:.2f}% (FR={rec['polar_model_fall_recall_mean']*100:.1f}%)",
                    flush=True,
                )
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    else:
        print("  [2.2a] Timing Jitter already saved, skipping.", flush=True)

    # (b) Sampling-rate mismatch (80..120 Hz)
    if len(results.get("rate_mismatch", [])) < len(RATE_HZ_LIST):
        results["rate_mismatch"] = []
        print("\n  [2.2b] Sampling-Rate Mismatch (80..120 Hz):", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for rate_hz in RATE_HZ_LIST:
                tasks = [(i, te_samples[i]["path"], rate_hz) for i in range(len(te_samples))]
                out_list = list(ex.map(_worker_rate, tasks))
                X_r = np.stack([o[1] for o in out_list], axis=0)
                X_p = np.stack([o[2] for o in out_list], axis=0)
                mr = _eval_preds(y_te, _predict_batch(model_raw, X_r))
                mp = _eval_preds(y_te, _predict_batch(model_pol, X_p))
                rec = {"rate_hz": rate_hz, "raw_model": mr, "polar_model": mp}
                results["rate_mismatch"].append(rec)
                print(
                    f"    rate={rate_hz:5.1f} Hz | RawModel={mr['acc']*100:.2f}% (FR={mr['fall_recall']*100:.1f}%) | "
                    f"PolarModel={mp['acc']*100:.2f}% (FR={mp['fall_recall']*100:.1f}%)",
                    flush=True,
                )
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    else:
        print("  [2.2b] Sampling-Rate Mismatch already saved, skipping.", flush=True)

    # (c) Window time shifts (-1.5..+1.5 s)
    if len(results.get("window_shift", [])) < len(SHIFT_S_LIST):
        results["window_shift"] = []
        print("\n  [2.2c] Window Time Shifts (-1.5..+1.5 s):", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for shift_s in SHIFT_S_LIST:
                tasks = [(i, te_samples[i]["path"], shift_s) for i in range(len(te_samples))]
                out_list = list(ex.map(_worker_shift, tasks))
                X_r = np.stack([o[1] for o in out_list], axis=0)
                X_p = np.stack([o[2] for o in out_list], axis=0)
                mr = _eval_preds(y_te, _predict_batch(model_raw, X_r))
                mp = _eval_preds(y_te, _predict_batch(model_pol, X_p))
                rec = {"shift_s": shift_s, "raw_model": mr, "polar_model": mp}
                results["window_shift"].append(rec)
                print(
                    f"    shift={shift_s:+4.1f} s | RawModel={mr['acc']*100:.2f}% (FR={mr['fall_recall']*100:.1f}%) | "
                    f"PolarModel={mp['acc']*100:.2f}% (FR={mp['fall_recall']*100:.1f}%)",
                    flush=True,
                )
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    else:
        print("  [2.2c] Window Time Shifts already saved, skipping.", flush=True)

    print(f"Saved T2.2 -> {out_path}", flush=True)
    return results


# ============================================================
# TIER 3.3: QUICK UNSUPERVISED AdaBN ON 4-FOLD LORO
# ============================================================

def apply_adabn(model, X_target, batch_size=32):
    """Unsupervised Adaptive BatchNorm: recompute BN running stats on unlabeled target domain."""
    m = copy.deepcopy(model)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.reset_running_stats()
            mod.momentum = None  # exact cumulative moving average over target domain
            mod.train()
    with torch.no_grad():
        n = len(X_target)
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X_target[i:i + batch_size].astype(np.float32))
            if len(xb) < 2:
                continue
            _ = m(xb)
    m.eval()
    return m


def run_t3_3_loro_adabn(X8, y, rooms):
    print("\n" + "=" * 72)
    print("TIER 3.3: UNSUPERVISED ADAPTIVE BATCHNORM (AdaBN) ON 4-FOLD LORO")
    print("=" * 72)
    unique_rooms = sorted(np.unique(rooms).tolist())
    per_room = []
    y_all_te, p_base_all, p_ada_all = [], [], []

    for r_i, r in enumerate(unique_rooms):
        te_mask = (rooms == r)
        trval_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]
        tr_idx, iv_idx = train_test_split(
            trval_idx, test_size=0.12, random_state=666 + r_i, stratify=y[trval_idx]
        )
        t0 = time.time()
        res = train_leakage_free(
            X8[tr_idx], y[tr_idx], X8[iv_idx], y[iv_idx], X8[te_idx], y[te_idx],
            arch_name="multimodal", seed=666
        )
        model = res["model"].eval()
        X_te = X8[te_idx].astype(np.float32)
        y_te = y[te_idx]

        p_base = _predict_batch(model, X_te)
        model_ada = apply_adabn(model, X_te, batch_size=32)
        p_ada = _predict_batch(model_ada, X_te)

        mb = _eval_preds(y_te, p_base)
        ma = _eval_preds(y_te, p_ada)
        delta = ma["acc"] - mb["acc"]
        print(
            f"  Room {r} ({time.time()-t0:.1f}s): Base={mb['acc']*100:.2f}% (FR={mb['fall_recall']*100:.1f}%) -> "
            f"AdaBN={ma['acc']*100:.2f}% (FR={ma['fall_recall']*100:.1f}%) | delta={delta*100:+.2f}%"
        )
        per_room.append({
            "room": str(r),
            "n_test": int(len(y_te)),
            "base": mb,
            "adabn": ma,
            "acc_delta": float(delta),
        })
        y_all_te.append(y_te)
        p_base_all.append(p_base)
        p_ada_all.append(p_ada)

    py = np.concatenate(y_all_te)
    pb = np.concatenate(p_base_all)
    pa = np.concatenate(p_ada_all)
    b_only = int(np.sum((pb == py) & (pa != py)))
    a_only = int(np.sum((pb != py) & (pa == py)))
    mcnemar_p = float(binomtest(a_only, a_only + b_only, 0.5).pvalue) if (a_only + b_only) > 0 else 1.0
    base_accs = [x["base"]["acc"] for x in per_room]
    ada_accs = [x["adabn"]["acc"] for x in per_room]
    _, t_p = ttest_rel(ada_accs, base_accs)

    out = {
        "per_room": per_room,
        "summary": {
            "base_acc_mean": float(np.mean(base_accs)),
            "base_acc_std": float(np.std(base_accs, ddof=1)),
            "adabn_acc_mean": float(np.mean(ada_accs)),
            "adabn_acc_std": float(np.std(ada_accs, ddof=1)),
            "mean_delta": float(np.mean(ada_accs) - np.mean(base_accs)),
            "mcnemar_adabn_only": a_only,
            "mcnemar_base_only": b_only,
            "mcnemar_p": mcnemar_p,
            "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
            "pooled_base": _eval_preds(py, pb),
            "pooled_adabn": _eval_preds(py, pa),
        },
    }
    out_path = os.path.join(OUT_DIR, "t3_loro_adabn.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved T3.3 -> {out_path}")
    print(
        f"  LORO AdaBN Summary: {out['summary']['base_acc_mean']*100:.2f}±{out['summary']['base_acc_std']*100:.2f}% -> "
        f"{out['summary']['adabn_acc_mean']*100:.2f}±{out['summary']['adabn_acc_std']*100:.2f}% "
        f"(delta={out['summary']['mean_delta']*100:+.2f}%, McNemar p={mcnemar_p:.4g})"
    )
    return out


# ============================================================
# TIER 2.3b: CSIMultimodalNet_Lite (5-Seed) + On-Chip Trade-off Curve
# ============================================================

class CSIMultimodalNetLite(nn.Module):
    """Compact 8-channel variant (c1=16, c2=32, c3=48, BiGRU hid=24) matching esp32_s3_opt_bench."""
    def __init__(self, in_channels=8, num_classes=7):
        super().__init__()
        self.input_se = SEBlock(in_channels, reduction=2)
        self.stage1 = ResConvBlock(in_channels, 16, stride=(1, 1), use_se=True)
        self.stage2 = ResConvBlock(16, 32, stride=(2, 1), use_se=True)
        self.stage3 = ResConvBlock(32, 48, stride=(2, 1), use_se=True)
        self.gru = nn.GRU(48, 24, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(48, 24), nn.Tanh(), nn.Linear(24, 1))
        self.classifier = nn.Sequential(
            nn.LayerNorm(48),
            nn.Linear(48, 48),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(48, num_classes),
        )

    def forward(self, x):
        x = self.input_se(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = x.mean(dim=2).permute(0, 2, 1)
        out, _ = self.gru(x)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (out * w).sum(dim=1)
        return self.classifier(ctx)


def run_t2_3_lite_and_tradeoff(X8, y):
    print("\n" + "=" * 72)
    print("TIER 2.3b: CSIMultimodalNet_Lite (5-SEED) + ON-CHIP TRADE-OFF CURVE")
    print("=" * 72)
    from torch.utils.data import TensorDataset, DataLoader
    import torch.optim as optim

    idx_all = np.arange(len(y))
    n_params_lite = sum(p.numel() for p in CSIMultimodalNetLite(8, 7).parameters())
    print(f"  CSIMultimodalNet_Lite params = {n_params_lite:,}")

    per_seed = []
    pooled_y, pooled_p = [], []
    for seed in SEEDS:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=seed + 1000, stratify=y[trval_idx])
        set_seed(seed)
        model = CSIMultimodalNetLite(8, 7)
        opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
        crit = nn.CrossEntropyLoss(label_smoothing=0.08)
        tr_loader = DataLoader(TensorDataset(torch.from_numpy(X8[tr_idx].astype(np.float32)), torch.from_numpy(y[tr_idx])), batch_size=32, shuffle=True, num_workers=0)
        X_iv = torch.from_numpy(X8[iv_idx].astype(np.float32))
        y_iv = y[iv_idx]
        X_te = torch.from_numpy(X8[te_idx].astype(np.float32))
        y_te = y[te_idx]

        best_iv, best_sd, wait = -1.0, None, 0
        for ep in range(1, 36):
            model.train()
            for xb, yb in tr_loader:
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                iv_acc = float(accuracy_score(y_iv, model(X_iv).argmax(dim=1).numpy()))
            if iv_acc > best_iv:
                best_iv = iv_acc
                best_sd = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= 10:
                    break
        model.load_state_dict(best_sd)
        model.eval()
        with torch.no_grad():
            preds = model(X_te).argmax(dim=1).numpy()
        m = _eval_preds(y_te, preds)
        print(f"    Lite Seed {seed}: Acc={m['acc']*100:.2f}% | F1={m['f1']:.4f} | FallRec={m['fall_recall']*100:.1f}%")
        per_seed.append({"seed": seed, **m})
        pooled_y.append(y_te)
        pooled_p.append(preds)

    py, pp = np.concatenate(pooled_y), np.concatenate(pooled_p)
    lite_accs = [r["acc"] for r in per_seed]
    lite_frs = [r["fall_recall"] for r in per_seed]

    # Merge with real ESP32-S3 hardware benchmark JSON
    hw_path = os.path.join(OUT_DIR, "t2_esp32s3_opt_bench_raw.json")
    hw = json.load(open(hw_path)) if os.path.exists(hw_path) else {}

    out = {
        "lite_params": int(n_params_lite),
        "lite_per_seed": per_seed,
        "lite_summary": {
            "acc_mean": float(np.mean(lite_accs)),
            "acc_std": float(np.std(lite_accs, ddof=1)),
            "fall_recall_mean": float(np.mean(lite_frs)),
            "fall_recall_std": float(np.std(lite_frs, ddof=1)),
            "pooled": _eval_preds(py, pp),
        },
        "esp32s3_hardware_bench": hw,
        "tradeoff_variants": [
            {
                "name": "CSIMultimodalNet_Full (8-ch)",
                "params": 157128,
                "int8_weight_kb": round(157128 / 1024.0, 1),
                "acc_5seed_mean": 0.8875,
                "acc_5seed_std": 0.0165,
                "fall_recall_5seed": 0.9750,
                "esp32s3_fp32_o3_ms": hw.get("full157k_fp32_ms"),
                "esp32s3_int8_scalar_o2_ms": 3531.96,
                "esp32s3_int8_pie_ms": hw.get("full157k_int8_pie_ms"),
                "esp32s3_fe_opt_ms": hw.get("fe_opt_ms"),
                "esp32s3_end_to_end_ms": round(hw.get("fe_opt_ms", 0) + hw.get("full157k_int8_pie_ms", 0), 2),
            },
            {
                "name": "CSIMultimodalNet_Lite (8-ch)",
                "params": int(n_params_lite),
                "int8_weight_kb": round(n_params_lite / 1024.0, 1),
                "acc_5seed_mean": float(np.mean(lite_accs)),
                "acc_5seed_std": float(np.std(lite_accs, ddof=1)),
                "fall_recall_5seed": float(np.mean(lite_frs)),
                "esp32s3_int8_pie_ms": hw.get("lite_8ch_int8_pie_ms"),
                "esp32s3_fe_opt_ms": hw.get("fe_opt_ms"),
                "esp32s3_end_to_end_ms": round(hw.get("fe_opt_ms", 0) + hw.get("lite_8ch_int8_pie_ms", 0), 2),
            },
            {
                "name": "ESPFiCNN (3-ch Amp)",
                "params": 28423,
                "int8_weight_kb": round(28423 / 1024.0, 1),
                "acc_5seed_mean": 0.8170,
                "acc_5seed_std": 0.0327,
                "fall_recall_5seed": 0.9625,
                "esp32s3_fp32_o3_ms": hw.get("espficnn_28k_fp32_ms"),
                "esp32s3_int8_pie_ms": hw.get("espficnn_28k_int8_pie_ms"),
            },
        ],
    }
    out_path = os.path.join(OUT_DIR, "t2_onchip_tradeoff_curve.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved T2.3 -> {out_path}")
    return out


def main():
    d = np.load(MAIN_CACHE)
    X8 = d["X"][:, :8]
    y = d["y"]
    rooms = d["environment"]

    if not os.path.exists(os.path.join(OUT_DIR, "t2_int8_5seeds.json")):
        run_t2_1_int8_5seeds(X8, y)
    else:
        print("Skipping T2.1 (already saved: t2_int8_5seeds.json)", flush=True)
    rob_path = os.path.join(OUT_DIR, "t2_extended_robustness.json")
    rob_done = False
    if os.path.exists(rob_path):
        _r = json.load(open(rob_path))
        rob_done = (len(_r.get("jitter", [])) >= len(JITTER_MS_LIST) and len(_r.get("rate_mismatch", [])) >= len(RATE_HZ_LIST) and len(_r.get("window_shift", [])) >= len(SHIFT_S_LIST))
    if not rob_done:
        run_t2_2_extended_robustness()
    else:
        print("Skipping T2.2 (already complete: t2_extended_robustness.json)", flush=True)
    if not os.path.exists(os.path.join(OUT_DIR, "t2_onchip_tradeoff_curve.json")):
        run_t2_3_lite_and_tradeoff(X8, y)
    else:
        print("Skipping T2.3b (already saved: t2_onchip_tradeoff_curve.json)", flush=True)
    if not os.path.exists(os.path.join(OUT_DIR, "t3_loro_adabn.json")):
        run_t3_3_loro_adabn(X8, y, rooms)
    else:
        print("Skipping T3.3 (already saved: t3_loro_adabn.json)", flush=True)


if __name__ == "__main__":
    main()
