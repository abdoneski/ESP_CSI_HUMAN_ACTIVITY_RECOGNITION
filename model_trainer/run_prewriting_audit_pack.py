#!/usr/bin/env python3
"""
Pre-Writing Audit Pack (Tier 0 + Tier 2) for Abdo-WHAR.
Executes:
  1. Missing 2 seeds [123, 777] for the 4 Stage-4 component ablations
     (no_input_se, no_stage_se, no_gru, no_attn) using the exact deterministic
     recipe from run_rigorous_benchmarks.py, merging with existing [42, 666, 999]
     into canonical 5-seed order [42, 123, 666, 777, 999] with paired-t vs Full.
  2. Unified Statistical Policy Table (Item 1): paired-t primary (5-seed, LOSO,
     LORO) with Holm-Bonferroni correction; disjoint-trial McNemar secondary for
     LOSO/LORO; no pseudo-replicated pooled McNemar as primary.
  3. 7.0s (20-frame) Confusion Matrix & Per-Class Report extraction (Item 5).
  4. Unified Channel-Subset Table & Doppler share of physics gain (Item 10).
  5. Prior-Shift / PPV-at-Base-Rate analysis for Fall Detection (Item 11).
  6. INT8 vs FP32 Per-Seed Paired Deltas & Parity Table (Item 12).
  7. Reproducibility Metadata Block with SHA-256 hashes (Item 13).
"""

import os
import sys
import json
import math
import time
import hashlib
import platform
import subprocess
import numpy as np
from scipy import stats

import torch
import run_rigorous_benchmarks as rrb

OUT_DIR = "./model_out/rigorous_audit"
MASTER_PATH = os.path.join(OUT_DIR, "master_verified_results.json")
PACK_PATH = os.path.join(OUT_DIR, "prewriting_audit_pack.json")
SEEDS_5 = [42, 123, 666, 777, 999]
SEEDS_EXISTING = [42, 666, 999]
SEEDS_MISSING = [123, 777]


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def sha256_file(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_missing_ablation_seeds(master):
    print("=== [1/6] Running missing seeds [123, 777] for 4 component ablations ===")
    d = np.load(rrb.MAIN_CACHE)
    X11, y = d["X"], d["y"]
    full_5seed = master["stage1_baselines"]["summaries"]["Multimodal_8ch_5Seed"]
    full_accs = np.array(full_5seed["per_run_acc"], dtype=float)
    full_f1s = np.array(full_5seed["per_run_f1"], dtype=float)

    s4_ablat = master["stage4_ablations_quant_latency"]["component_ablations"]
    results = {
        "seeds": SEEDS_5,
        "reference_full": {
            "params": full_5seed["params"],
            "per_seed_acc": [float(x) for x in full_accs],
            "per_seed_f1": [float(x) for x in full_f1s],
            "acc_mean": float(full_accs.mean()),
            "acc_sd": float(full_accs.std(ddof=1)),
            "f1_mean": float(full_f1s.mean()),
            "f1_sd": float(full_f1s.std(ddof=1)),
        },
        "variants": {},
    }

    partial_path = os.path.join(OUT_DIR, "ablation_5seed_partial.json")
    partial = json.load(open(partial_path))["seeds_completed_missing"] if os.path.exists(partial_path) else {}

    for comp in ["no_input_se", "no_stage_se", "no_gru", "no_attn"]:
        t0 = time.time()
        old = s4_ablat[comp]
        if comp in partial:
            print(f"  Reusing saved [123, 777] for {comp} from ablation_5seed_partial.json", flush=True)
            acc_123 = float(partial[comp]["123"]["acc"])
            acc_777 = float(partial[comp]["777"]["acc"])
            f1_123 = float(partial[comp]["123"]["f1"])
            f1_777 = float(partial[comp]["777"]["f1"])
        else:
            print(f"  Running {comp} on seeds {SEEDS_MISSING} ...", flush=True)
            _, summ_new = rrb.run_5seed_experiment(
                X11[:, :8], y, comp, f"Comp_{comp}_missing", seeds=SEEDS_MISSING
            )
            acc_123, acc_777 = summ_new["per_run_acc"][0], summ_new["per_run_acc"][1]
            f1_123, f1_777 = summ_new["per_run_f1"][0], summ_new["per_run_f1"][1]

        # Map existing [42, 666, 999] + new [123, 777] into canonical [42, 123, 666, 777, 999]
        acc_map = {
            42: old["per_run_acc"][0],
            666: old["per_run_acc"][1],
            999: old["per_run_acc"][2],
            123: acc_123,
            777: acc_777,
        }
        f1_map = {
            42: old["per_run_f1"][0],
            666: old["per_run_f1"][1],
            999: old["per_run_f1"][2],
            123: f1_123,
            777: f1_777,
        }
        accs = np.array([acc_map[s] for s in SEEDS_5], dtype=float)
        f1s = np.array([f1_map[s] for s in SEEDS_5], dtype=float)
        deltas = accs - full_accs
        t_stat, t_p = stats.ttest_rel(accs, full_accs)

        results["variants"][comp] = {
            "params": int(old["params"]),
            "param_delta_vs_full": int(old["params"]) - int(full_5seed["params"]),
            "per_seed_acc": [float(x) for x in accs],
            "per_seed_f1": [float(x) for x in f1s],
            "per_seed_delta_vs_full": [float(x) for x in deltas],
            "acc_mean": float(accs.mean()),
            "acc_sd": float(accs.std(ddof=1)),
            "f1_mean": float(f1s.mean()),
            "f1_sd": float(f1s.std(ddof=1)),
            "mean_delta_vs_full": float(deltas.mean()),
            "paired_t_stat": float(t_stat),
            "paired_t_p": float(t_p),
            "significant_005": bool(t_p < 0.05),
        }
        print(
            f"    {comp} (params={old['params']}): "
            f"{accs.mean()*100:.2f}% +/- {accs.std(ddof=1)*100:.2f}% "
            f"(delta={deltas.mean()*100:+.2f}%, paired-t p={t_p:.4f}) "
            f"[{time.time()-t0:.1f}s]",
            flush=True,
        )
    return results


def build_channel_subset_table(master):
    print("=== [2/6] Building unified channel-subset table (Item 10) ===")
    s1 = master["stage1_baselines"]["summaries"]
    s2a = master["stage2_2a_controls"]["summaries"]
    s2b = master["stage2_2b_controls"]["summaries"]

    amp = s1["MatchedAmp157k_5Seed"]
    full = s1["Multimodal_8ch_5Seed"]
    total_gain = full["acc_mean"] - amp["acc_mean"]

    rows = [
        ("MatchedAmp_157k (Ch 0-2: Amp+Diff+DWT)", amp, 5),
        ("Amp + Raw Wrapped Phase (5ch)", s2a["Amp_plus_RawPhase_Ch0_2_8_9"], 5),
        ("Amp + Sanitized Phase (5ch)", s2a["Amp_plus_SanPhase_Ch0_4"], 5),
        ("Amp + All Doppler (6ch: Amp+DopPos/Neg+Conj)", s2b["Amp_plus_AllDop_Ch0_2_5_7"], 5),
        ("Doppler-Only (3ch: DopPos/Neg+Conj)", s2b["DopplerOnly_Ch5_7"], 3),
        ("Sanitized-Phase-Only (2ch)", s2b["PhaseSanOnly_Ch3_4"], 3),
        ("Full 8-ch (Sanitized Conj variant)", s2b["Full_8ch_SanConj_Ch0_6_10"], 5),
        ("Full 8-ch Multimodal (Shipped)", full, 5),
    ]
    out = []
    for name, obj, n_seeds in rows:
        delta = obj["acc_mean"] - amp["acc_mean"]
        share = (delta / total_gain * 100.0) if total_gain != 0 else 0.0
        out.append({
            "variant": name,
            "n_seeds": int(obj.get("n_runs", n_seeds)),
            "params": int(obj["params"]),
            "acc_mean": float(obj["acc_mean"]),
            "acc_sd": float(obj["acc_sd"]),
            "f1_mean": float(obj["f1_mean"]),
            "f1_sd": float(obj["f1_sd"]),
            "delta_vs_matched_amp": float(delta),
            "pct_of_total_physics_gain": float(share),
            "fall_recall_pooled": float(obj.get("fall_recall_pooled", 0.0)),
            "walk_jump_errors": int(obj.get("walk_to_jump_total", 0) + obj.get("jump_to_walk_total", 0)),
        })
    return {
        "total_physics_gain_pp": float(total_gain * 100.0),
        "doppler_share_of_gain_pct": float(
            (s2b["Amp_plus_AllDop_Ch0_2_5_7"]["acc_mean"] - amp["acc_mean"]) / total_gain * 100.0
        ),
        "rows": out,
    }


def build_ppv_prior_shift(master):
    print("=== [3/6] Computing Fall PPV under realistic base rates (Item 11) ===")
    # Class index 1 is "fall"
    models = {
        "Multimodal_8ch_9.5s_5seed": master["stage1_baselines"]["summaries"]["Multimodal_8ch_5Seed"],
        "Multimodal_8ch_7.0s_5seed": master["stage4_ablations_quant_latency"]["window_retrained"]["7.0s_20frames"],
    }
    base_rates = [1.0 / 7.0, 0.1, 0.01, 0.001, 0.0001]
    out = {}
    for name, obj in models.items():
        cm = np.array(obj["confusion_matrix_pooled"], dtype=int)
        tp = int(cm[1, 1])
        fn = int(cm[1, :].sum() - tp)
        fp = int(cm[:, 1].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)
        fpr_ci95 = wilson_ci(fp, fp + tn)
        tpr_ci95 = wilson_ci(tp, tp + fn)

        curve = []
        for pi in base_rates:
            ppv_pt = (tpr * pi) / (tpr * pi + fpr * (1.0 - pi)) if (tpr * pi + fpr * (1.0 - pi)) > 0 else 0.0
            fpr_hi = fpr_ci95[1]
            ppv_worst_ci95 = (tpr * pi) / (tpr * pi + fpr_hi * (1.0 - pi))
            curve.append({
                "prevalence_pi": pi,
                "ppv_point": float(ppv_pt),
                "ppv_at_fpr_ci95_upper": float(ppv_worst_ci95),
            })
        out[name] = {
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "tpr": float(tpr), "tpr_wilson_95": tpr_ci95,
            "fpr": float(fpr), "fpr_wilson_95": fpr_ci95,
            "ppv_curve": curve,
        }
    return out


def build_int8_paired_table(master):
    print("=== [4/6] Building INT8 vs FP32 per-seed parity table (Item 12) ===")
    t2i = master["t2_int8_5seeds"]
    pairs = []
    fp32_accs, int8_accs, agrees = [], [], []
    for r in t2i["per_seed"]:
        a_fp = float(r["c_fp32"]["acc"])
        a_i8 = float(r["c_int8"]["acc"])
        ag = float(r["c_fp32_vs_c_int8_agreement"])
        fp32_accs.append(a_fp)
        int8_accs.append(a_i8)
        agrees.append(ag)
        pairs.append({
            "seed": int(r["seed"]),
            "c_fp32_acc": a_fp,
            "c_int8_acc": a_i8,
            "delta_int8_minus_fp32": a_i8 - a_fp,
            "agreement": ag,
            "agreement_count": int(round(ag * 224)),
            "fall_recall_fp32": float(r["c_fp32"]["fall_recall"]),
            "fall_recall_int8": float(r["c_int8"]["fall_recall"]),
            "mean_max_logit_diff": float(r["c_fp32_vs_c_int8_mean_max_logit_diff"]),
        })
    fp32_arr = np.array(fp32_accs)
    int8_arr = np.array(int8_accs)
    t_stat, t_p = stats.ttest_rel(int8_arr, fp32_arr)
    return {
        "pairs": pairs,
        "fp32_mean": float(fp32_arr.mean()),
        "fp32_sd": float(fp32_arr.std(ddof=1)),
        "int8_mean": float(int8_arr.mean()),
        "int8_sd": float(int8_arr.std(ddof=1)),
        "mean_delta": float((int8_arr - fp32_arr).mean()),
        "paired_t_stat": float(t_stat),
        "paired_t_p": float(t_p),
        "pooled_agreement_count": int(sum(p["agreement_count"] for p in pairs)),
        "pooled_agreement_total": 1120,
        "pooled_agreement_rate": float(sum(p["agreement_count"] for p in pairs) / 1120.0),
    }


def build_reproducibility_block():
    print("=== [5/6] Collecting reproducibility metadata (Item 13) ===")
    opt_bin = "./esp32_s3_opt_bench/build/esp32_s3_opt_bench.bin"
    eval_bin = "./esp32_s3_onchip_eval/build/esp32_s3_onchip_eval.bin"
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "host_os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "seeds_5seed": SEEDS_5,
        "esp_idf_version": "v6.1-dev (xtensa-esp-elf GCC, ESP32-S3 QFN56 rev v0.2, 240 MHz, 8 MB Octal PSRAM)",
        "compiler_flags": {
            "esp32_s3_onchip_eval_baseline": "-O2 (scalar)",
            "esp32_s3_opt_bench_simd": "-O3 + custom 128-bit Xtensa LX7 PIE SIMD (ee.vmulas.s8.accx)",
        },
        "binaries": {
            "esp32_s3_onchip_eval_bin_bytes": os.path.getsize(eval_bin) if os.path.exists(eval_bin) else None,
            "esp32_s3_onchip_eval_sha256": sha256_file(eval_bin),
            "esp32_s3_opt_bench_bin_bytes": os.path.getsize(opt_bin) if os.path.exists(opt_bin) else None,
            "esp32_s3_opt_bench_sha256": sha256_file(opt_bin),
        },
        "key_file_sha256": {
            "best_audited_seed666.pth": sha256_file(os.path.join(OUT_DIR, "best_audited_seed666.pth")),
            "csi_opt_kernels.c": sha256_file("./esp32_s3_opt_bench/main/csi_opt_kernels.c"),
            "run_rigorous_benchmarks.py": sha256_file("./run_rigorous_benchmarks.py"),
        },
    }


def main():
    with open(MASTER_PATH) as f:
        master = json.load(f)

    pack = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "statistical_policy": {
            "primary_5seed": "Two-sided paired t-test across n=5 seeds (df=4) with Holm-Bonferroni correction across the family of comparisons.",
            "secondary_loso_loro": "Two-sided paired t-test across disjoint folds (n=8 LOSO, n=4 LORO) and exact McNemar test across disjoint held-out trials (N=2,240), both Holm-Bonferroni adjusted. Pseudo-replicated pooled 5-seed McNemar (n=1,120) is excluded as primary.",
            "tests": master["t1_protocol_completeness_holm"]["paired_tests_holm"],
        },
        "component_ablations_5seed": run_missing_ablation_seeds(master),
        "window_7s_cm_and_report": {
            "n_runs": master["stage4_ablations_quant_latency"]["window_retrained"]["7.0s_20frames"]["n_runs"],
            "acc_mean": master["stage4_ablations_quant_latency"]["window_retrained"]["7.0s_20frames"]["acc_mean"],
            "acc_sd": master["stage4_ablations_quant_latency"]["window_retrained"]["7.0s_20frames"]["acc_sd"],
            "fall_recall_pooled": master["stage4_ablations_quant_latency"]["window_retrained"]["7.0s_20frames"]["fall_recall_pooled"],
            "fall_prec_pooled": master["stage4_ablations_quant_latency"]["window_retrained"]["7.0s_20frames"]["fall_prec_pooled"],
            "confusion_matrix_pooled": master["stage4_ablations_quant_latency"]["window_retrained"]["7.0s_20frames"]["confusion_matrix_pooled"],
            "classification_report": master["stage4_ablations_quant_latency"]["window_retrained"]["7.0s_20frames"]["classification_report"],
        },
        "channel_subset_unified_table": build_channel_subset_table(master),
        "fall_ppv_prior_shift": build_ppv_prior_shift(master),
        "int8_vs_fp32_paired_table": build_int8_paired_table(master),
        "reproducibility_block": build_reproducibility_block(),
    }

    print("=== [6/6] Saving prewriting_audit_pack.json & updating master_verified_results.json ===")
    with open(PACK_PATH, "w") as f:
        json.dump(pack, f, indent=2)

    master["prewriting_audit_pack"] = pack
    with open(MASTER_PATH, "w") as f:
        json.dump(master, f, indent=2)

    print("DONE! Saved:", PACK_PATH)


if __name__ == "__main__":
    main()
