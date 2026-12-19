#!/usr/bin/env python3
"""
Full 224-Trial Real ESP-Fi Validation:
  Incremental Ring-Buffer DSP (10 consecutive 32-packet streaming hops)
  vs. Traditional Full-Window Batch DSP

Compiles the EXACT C DSP source code from firmware/esp32_s3_ring_bench/main/csi_opt_kernels.c
into a host shared library (/tmp/libcsi_ring_host.so) with zero math changes, then runs
best_audited_seed666.pth (CSIMultimodalNet) on both feature sets across all 224 untouched
Seed-666 ESP-Fi test trials.
"""

import os
import json
import ctypes
import subprocess
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, recall_score

import torch
import build_audited_cache as bac
import run_rigorous_benchmarks as rrb

DATA_DIR = "./ESP-Fi_dataset"
CKPT_PATH = "./model_out/rigorous_audit/best_audited_seed666.pth"
KERNELS_C = "../firmware/esp32_s3_ring_bench/main/csi_opt_kernels.c"
OUT_JSON = "./model_out/rigorous_audit/t3_ring_vs_batch_224.json"

CH_NAMES = [
    "Ch0_Amp", "Ch1_DiffAmp", "Ch2_DWT_cA3",
    "Ch3_SanPhase", "Ch4_DiffSanPhase",
    "Ch5_DopplerPos", "Ch6_DopplerNeg", "Ch7_ConjDoppler",
]


def compile_host_dsp_lib():
    with open(KERNELS_C, "r") as f:
        src = f.read()

    # Slice exact FFT + DWT + Batch + Ring-Buffer DSP code verbatim
    s_fft = src.index("static inline void fft64_opt(")
    e_ring = src.index("/* =========================================================================\n * SubcarrierSelectorNet")
    dsp_body = src[s_fft:e_ring]

    host_c = f"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define EXT_RAM_BSS_ATTR
static inline int64_t esp_timer_get_time(void) {{ return 0; }}

typedef struct {{
    int64_t t_phase_us, t_amp_conj_us, t_dwt_us, t_fft_us, t_total_us;
}} fe_profile_t;
typedef struct {{
    int64_t t_ingest_us, t_dwt_us, t_fft_us, t_norm_us, t_total_us;
}} ring_fe_profile_t;

static uint8_t g_bitrev64[64];
static float g_tw_r[32], g_tw_i[32], g_hann64[64];

void csi_dsp_host_init(void) {{
    for (int i = 0; i < 64; i++) {{
        int r = 0;
        for (int b = 0; b < 6; b++) if (i & (1 << b)) r |= (1 << (5 - b));
        g_bitrev64[i] = (uint8_t)r;
    }}
    for (int k = 0; k < 32; k++) {{
        float ang = -6.28318530718f * (float)k / 64.0f;
        g_tw_r[k] = cosf(ang);
        g_tw_i[k] = sinf(ang);
    }}
    for (int i = 0; i < 64; i++) {{
        g_hann64[i] = 0.5f * (1.0f - cosf(6.28318530718f * i / 64.0f)) / 32.0f;
    }}
}}

{dsp_body}
"""
    c_path = "/tmp/csi_ring_host.c"
    so_path = "/tmp/libcsi_ring_host.so"
    with open(c_path, "w") as f:
        f.write(host_c)
    subprocess.run(
        ["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    lib.csi_dsp_host_init.argtypes = []
    lib.csi_extract_features_opt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.csi_ring_fe_init.argtypes = []
    lib.csi_ring_fe_warmup.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.csi_ring_fe_push_hop32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.csi_dsp_host_init()
    return lib


def load_raw_950_i8(csv_path):
    raw, _ = bac._parse_csv(csv_path)
    arr = raw[:950]
    if len(arr) < 950:
        arr = np.vstack([arr, np.zeros((950 - len(arr), 104), dtype=np.float32)])
    return np.ascontiguousarray(np.clip(np.rint(arr), -127, 127), dtype=np.int8)


def main():
    lib = compile_host_dsp_lib()
    samples = bac.discover_csv_samples(DATA_DIR)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    te_idx = np.asarray(ckpt["test_idx"], dtype=np.int64)
    N = len(te_idx)
    print(f"Validating Ring-Buffer vs. Traditional Batch C DSP on {N} real ESP-Fi Seed-666 test trials...", flush=True)

    # Preload raw int8 trials for all 224 test indices
    raws = [load_raw_950_i8(samples[i]["path"]) for i in te_idx]
    y_te = np.array([samples[i]["label"] for i in te_idx], dtype=np.int64)

    X_batch = np.empty((N, 8, 33, 28), dtype=np.float32)
    X_ring = np.empty((N, 8, 33, 28), dtype=np.float32)
    tmp_out = np.empty((8, 33, 28), dtype=np.float32)

    for i in range(N):
        cur = raws[i]
        prev = raws[(i - 1) % N]

        # 1. Traditional Batch DSP on exact 950-pkt window
        lib.csi_extract_features_opt(cur.ctypes.data, X_batch[i].ctypes.data, None)

        # 2. Incremental Ring-Buffer: warmup on [prev[-320:], cur[0..629]], then 10 x 32-pkt hops of cur[630..949]
        stream = np.ascontiguousarray(np.vstack([prev[-320:], cur]), dtype=np.int8)  # (1270, 104)
        lib.csi_ring_fe_warmup(stream[:950].ctypes.data, tmp_out.ctypes.data)
        for h in range(10):
            hop = np.ascontiguousarray(stream[950 + h * 32:950 + (h + 1) * 32])
            lib.csi_ring_fe_push_hop32(hop.ctypes.data, X_ring[i].ctypes.data, None)

    diff = np.abs(X_batch - X_ring)
    ch_stats = {}
    for ch in range(8):
        ch_stats[CH_NAMES[ch]] = {
            "mean_abs_diff": float(diff[:, ch].mean()),
            "p95_abs_diff": float(np.percentile(diff[:, ch], 95)),
            "max_abs_diff": float(diff[:, ch].max()),
        }

    # Evaluate frozen audited Seed-666 CSIMultimodalNet
    model = rrb.CSIMultimodalNet(in_channels=8, num_classes=rrb.NUM_CLASSES)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        log_b = model(torch.from_numpy(X_batch)).numpy()
        log_r = model(torch.from_numpy(X_ring)).numpy()

    pred_b = log_b.argmax(axis=1)
    pred_r = log_r.argmax(axis=1)

    acc_b = float(accuracy_score(y_te, pred_b) * 100.0)
    f1_b = float(f1_score(y_te, pred_b, average="macro", zero_division=0) * 100.0)
    fr_b = float(recall_score(y_te, pred_b, labels=[1], average=None, zero_division=0)[0] * 100.0)

    acc_r = float(accuracy_score(y_te, pred_r) * 100.0)
    f1_r = float(f1_score(y_te, pred_r, average="macro", zero_division=0) * 100.0)
    fr_r = float(recall_score(y_te, pred_r, labels=[1], average=None, zero_division=0)[0] * 100.0)

    agree = int(np.sum(pred_b == pred_r))
    ok_b = (pred_b == y_te)
    ok_r = (pred_r == y_te)
    b_only = int(np.sum(ok_b & ~ok_r))
    r_only = int(np.sum(~ok_b & ok_r))
    n_disc = b_only + r_only
    p_mcn = float(binomtest(b_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    ldiff = np.abs(log_b - log_r)
    res = {
        "protocol": "Exact C DSP kernels (csi_opt_kernels.c) compiled with gcc -O3 on 224 untouched Seed-666 ESP-Fi trials (warmup prev[-320:]+cur[:630], then 10x32-pkt hops)",
        "n_trials": int(N),
        "global_fe_mean_abs_diff": float(diff.mean()),
        "global_fe_max_abs_diff": float(diff.max()),
        "per_channel_diff": ch_stats,
        "batch_c_dsp": {"acc": round(acc_b, 4), "f1": round(f1_b, 4), "fall_recall": round(fr_b, 4)},
        "ring_buffer_c_dsp": {"acc": round(acc_r, 4), "f1": round(f1_r, 4), "fall_recall": round(fr_r, 4)},
        "ring_minus_batch_acc_pp": round(acc_r - acc_b, 4),
        "prediction_agreement_n": agree,
        "prediction_agreement_pct": round(100.0 * agree / N, 4),
        "logit_mean_abs_diff": float(ldiff.mean()),
        "logit_max_abs_diff": float(ldiff.max()),
        "mcnemar_batch_only": b_only,
        "mcnemar_ring_only": r_only,
        "mcnemar_exact_p": p_mcn,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)

    print("\n=== 224-Trial Real ESP-Fi: Traditional Batch C DSP vs. Incremental Ring-Buffer C DSP ===")
    print(f"Traditional Batch : Acc={acc_b:.2f}% | F1={f1_b:.2f}% | FallRec={fr_b:.2f}%")
    print(f"Ring-Buffer (10x) : Acc={acc_r:.2f}% | F1={f1_r:.2f}% | FallRec={fr_r:.2f}%  (Δ={acc_r-acc_b:+.2f} pp)")
    print(f"Agreement         : {agree}/{N} ({100.0*agree/N:.2f}%) | McNemar exact p={p_mcn:.4f} (batch_only={b_only}, ring_only={r_only})")
    print(f"Global FE diff    : mean={diff.mean():.5f} | max={diff.max():.5f}")
    print(f"Logit diff        : mean={ldiff.mean():.5f} | max={ldiff.max():.5f}")
    print("\nPer-channel absolute difference (across 224 x 33 x 28):")
    for ch_name, st in ch_stats.items():
        print(f"  {ch_name:<18s}: mean={st['mean_abs_diff']:.5f} | p95={st['p95_abs_diff']:.5f} | max={st['max_abs_diff']:.5f}")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
