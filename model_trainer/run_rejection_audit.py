#!/usr/bin/env python3
"""
Post-Hoc Rejection, Fall-Margin PPV, and Open-Set OOD Audit (Zero Retraining)
for the 5 audited CSIMultimodalNet checkpoints (seeds 42, 123, 666, 777, 999).

Strictly leakage-free:
  - Per-class embeddings/centroids/covariance fit on `tr_idx` (n=1,792) only.
  - Rejection thresholds calibrated on `inner_val` (n=224) only.
  - All headline metrics evaluated on untouched `test` (n=224/seed, n=1,120 pooled).

Saves ledger to: ./model_out/rigorous_audit/exp_rejection_and_ood.json
"""

import json
import math
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn.functional as F

import run_rigorous_benchmarks as rrb

CACHE_PATH = os.path.join(".", "cache", "espfi_audited_11ch_cache.npz")
OUT_DIR = os.path.join(".", "model_out", "rigorous_audit")
OUT_JSON = os.path.join(OUT_DIR, "exp_rejection_and_ood.json")
SEEDS = [42, 123, 666, 777, 999]
COVERAGES = [1.00, 0.95, 0.90, 0.85, 0.80, 0.75]
PRIORS = [1.0 / 7.0, 1e-2, 1e-3, 1e-4]
FALL_CLS = 1


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return [round(max(0.0, c - h) * 100.0, 2), round(min(1.0, c + h) * 100.0, 2)]


def bayes_ppv(tpr, fpr, pi):
    denom = tpr * pi + fpr * (1.0 - pi)
    return 0.0 if denom <= 0 else (tpr * pi) / denom


@torch.no_grad()
def extract_logits_and_emb(model, X_np, batch_size=64):
    model.eval()
    logits_all, emb_all = [], []
    for s0 in range(0, len(X_np), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X_np[s0:s0 + batch_size]))
        x = model.input_channel_se(xb)
        x = model.stage1(x)
        x = model.stage2(x)
        x = model.stage3(x)
        seq = model.freq_pool(x).squeeze(2).permute(0, 2, 1)
        if model.gru is not None:
            seq, _ = model.gru(seq)
        if model.temporal_attn is not None:
            w = torch.softmax(model.temporal_attn(seq), dim=1)
            ctx = torch.sum(seq * w, dim=1)
        else:
            ctx = seq.mean(dim=1)
        # Penultimate LayerNorm(72) embedding before MLP head
        h = model.classifier[0](ctx)
        z = model.classifier(ctx)
        emb_all.append(h.cpu().numpy())
        logits_all.append(z.cpu().numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(emb_all, axis=0)


def fit_embedding_stats(emb_tr, y_tr, n_cls=7):
    # Cosine centroids
    normed = emb_tr / (np.linalg.norm(emb_tr, axis=1, keepdims=True) + 1e-8)
    centroids_cos = np.stack([normed[y_tr == c].mean(axis=0) for c in range(n_cls)], axis=0)
    centroids_cos /= (np.linalg.norm(centroids_cos, axis=1, keepdims=True) + 1e-8)

    # Shared-covariance Mahalanobis with shrinkage regularization
    means = np.stack([emb_tr[y_tr == c].mean(axis=0) for c in range(n_cls)], axis=0)
    centered = emb_tr - means[y_tr]
    cov = (centered.T @ centered) / max(len(emb_tr) - n_cls, 1)
    lam = 0.05 * np.trace(cov) / cov.shape[0]
    cov_reg = cov + lam * np.eye(cov.shape[0], dtype=cov.dtype)
    prec = np.linalg.inv(cov_reg)
    return centroids_cos, means, prec


def compute_scores(logits, emb, centroids_cos, means, prec):
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    msp = probs.max(axis=1)
    # Negated Energy score so HIGHER = more in-distribution (consistent across all metrics)
    neg_energy = torch.logsumexp(torch.from_numpy(logits), dim=1).numpy()
    # Cosine similarity to nearest class centroid (higher = more ID)
    en = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    cos_sim = (en @ centroids_cos.T).max(axis=1)
    # Negated Mahalanobis distance to nearest class centroid (higher = more ID)
    d2 = np.empty((len(emb), len(means)), dtype=np.float64)
    for c in range(len(means)):
        diff = emb - means[c]
        d2[:, c] = np.einsum("ij,jk,ik->i", diff, prec, diff)
    neg_maha = -np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    # Fall logit margin: z_fall - max_{c != fall} z_c
    other_cols = [c for c in range(logits.shape[1]) if c != FALL_CLS]
    fall_margin = logits[:, FALL_CLS] - logits[:, other_cols].max(axis=1)
    preds = logits.argmax(axis=1)
    return {
        "msp": msp,
        "neg_energy": neg_energy,
        "cos_sim": cos_sim,
        "neg_maha": neg_maha,
        "fall_margin": fall_margin,
        "preds": preds,
        "probs": probs,
    }


def make_synthetic_ood(X_te, seed):
    """Build realistic non-activity / corrupted CSI proxies in normalized (8,33,28) space."""
    rng = np.random.default_rng(seed + 9000)
    n, c, f, t = X_te.shape

    def zscore_per_ch(arr):
        m = arr.mean(axis=(2, 3), keepdims=True)
        s = arr.std(axis=(2, 3), keepdims=True) + 1e-8
        return ((arr - m) / s).astype(np.float32)

    # 1. Empty-room thermal white Gaussian noise (stationary, flat spectrum -> z-scored white noise)
    ood_empty_noise = zscore_per_ch(rng.standard_normal((n, c, f, t)).astype(np.float32))

    # 2. High-frequency impulse/interference burst (spikes in random bins)
    ood_impulse = rng.standard_normal((n, c, f, t)).astype(np.float32) * 0.2
    mask = rng.random((n, c, f, t)) < 0.04
    ood_impulse[mask] += rng.uniform(5.0, 12.0, size=mask.sum()).astype(np.float32)
    ood_impulse = zscore_per_ch(ood_impulse)

    # 3. Time-and-frequency scrambled real CSI (preserves marginal stats, destroys physics structure)
    ood_scrambled = X_te.copy()
    for i in range(n):
        perm_f = rng.permutation(f)
        perm_t = rng.permutation(t)
        ood_scrambled[i] = ood_scrambled[i][:, perm_f, :][:, :, perm_t]

    # 4. Channel-permuted real CSI (violates cross-channel physics relationship)
    ood_ch_perm = X_te[:, rng.permutation(c), :, :].copy()

    return {
        "empty_room_white_noise": ood_empty_noise,
        "rf_impulse_interference": ood_impulse,
        "tf_scrambled_csi": ood_scrambled,
        "channel_permuted_csi": ood_ch_perm,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cache = np.load(CACHE_PATH)
    X_all = cache["X"][:, :8].astype(np.float32)
    y_all = cache["y"].astype(np.int64)
    idx_all = np.arange(len(y_all))

    per_seed_data = []
    for seed in SEEDS:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y_all)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=seed + 1000, stratify=y_all[trval_idx])

        ckpt_path = os.path.join(OUT_DIR, f"best_audited_seed{seed}.pth")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert np.array_equal(np.asarray(ckpt["test_idx"]), te_idx), f"test_idx mismatch on seed {seed}"
        model = rrb.CSIMultimodalNet(in_channels=8, num_classes=7)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        z_tr, h_tr = extract_logits_and_emb(model, X_all[tr_idx])
        z_iv, h_iv = extract_logits_and_emb(model, X_all[iv_idx])
        z_te, h_te = extract_logits_and_emb(model, X_all[te_idx])

        cent_cos, means, prec = fit_embedding_stats(h_tr, y_all[tr_idx])
        s_iv = compute_scores(z_iv, h_iv, cent_cos, means, prec)
        s_te = compute_scores(z_te, h_te, cent_cos, means, prec)

        # Synthetic OOD suites
        ood_suites = make_synthetic_ood(X_all[te_idx], seed)
        ood_scores = {}
        for ood_name, X_ood in ood_suites.items():
            z_o, h_o = extract_logits_and_emb(model, X_ood)
            ood_scores[ood_name] = compute_scores(z_o, h_o, cent_cos, means, prec)

        per_seed_data.append({
            "seed": seed,
            "y_iv": y_all[iv_idx],
            "y_te": y_all[te_idx],
            "s_iv": s_iv,
            "s_te": s_te,
            "ood_scores": ood_scores,
        })
        acc_te = accuracy_score(y_all[te_idx], s_te["preds"]) * 100.0
        print(f"[Seed {seed}] Test Acc={acc_te:.2f}% | Extracted tr/iv/te + 4 OOD suites.", flush=True)

    # 1. Selective Classification (Risk-Coverage Curve; thresholds calibrated on inner_val per seed)
    score_keys = ["msp", "neg_energy", "cos_sim", "neg_maha"]
    risk_coverage = {}
    for sk in score_keys:
        rows = []
        for cov in COVERAGES:
            accs, f1s, covs_real, fr_sel, fp_sel = [], [], [], [], []
            for d in per_seed_data:
                if cov >= 1.0:
                    mask = np.ones(len(d["y_te"]), dtype=bool)
                else:
                    thr = float(np.quantile(d["s_iv"][sk], 1.0 - cov))
                    mask = d["s_te"][sk] >= thr
                yt_m = d["y_te"][mask]
                yp_m = d["s_te"]["preds"][mask]
                covs_real.append(float(mask.mean() * 100.0))
                accs.append(float(accuracy_score(yt_m, yp_m) * 100.0))
                f1s.append(float(f1_score(yt_m, yp_m, average="macro", zero_division=0) * 100.0))
                # Fall recall/precision among accepted
                f_tp = int(((yt_m == FALL_CLS) & (yp_m == FALL_CLS)).sum())
                f_fn = int(((yt_m == FALL_CLS) & (yp_m != FALL_CLS)).sum())
                f_fp = int(((yt_m != FALL_CLS) & (yp_m == FALL_CLS)).sum())
                fr_sel.append(100.0 * f_tp / max(f_tp + f_fn, 1))
                fp_sel.append(100.0 * f_tp / max(f_tp + f_fp, 1))
            rows.append({
                "target_coverage_pct": round(cov * 100.0, 1),
                "actual_coverage_pct": round(float(np.mean(covs_real)), 2),
                "sel_acc_mean": round(float(np.mean(accs)), 2),
                "sel_acc_std": round(float(np.std(accs, ddof=1)), 2),
                "sel_f1_mean": round(float(np.mean(f1s)), 2),
                "sel_fall_rec_mean": round(float(np.mean(fr_sel)), 2),
                "sel_fall_prec_mean": round(float(np.mean(fp_sel)), 2),
            })
        risk_coverage[sk] = rows

    # 2. Error-Detection AUROC (correct vs. misclassified on untouched test)
    error_det = {}
    for sk in score_keys:
        aucs = []
        for d in per_seed_data:
            correct = (d["s_te"]["preds"] == d["y_te"]).astype(np.int64)
            aucs.append(float(roc_auc_score(correct, d["s_te"][sk])))
        error_det[sk] = {
            "auroc_mean": round(float(np.mean(aucs)), 4),
            "auroc_std": round(float(np.std(aucs, ddof=1)), 4),
        }

    # 3. Synthetic OOD Detection AUROC (in-distribution test=1 vs. OOD=0)
    ood_auroc = {}
    ood_names = list(per_seed_data[0]["ood_scores"].keys())
    for oname in ood_names:
        ood_auroc[oname] = {}
        for sk in score_keys:
            aucs, fpr95s = [], []
            for d in per_seed_data:
                s_id = d["s_te"][sk]
                s_oo = d["ood_scores"][oname][sk]
                labels = np.concatenate([np.ones(len(s_id)), np.zeros(len(s_oo))])
                scores = np.concatenate([s_id, s_oo])
                aucs.append(float(roc_auc_score(labels, scores)))
                # Threshold at 95% ID TPR (calibrated on inner_val!)
                thr95 = float(np.quantile(d["s_iv"][sk], 0.05))
                fpr95s.append(float((s_oo >= thr95).mean() * 100.0))
            ood_auroc[oname][sk] = {
                "auroc_mean": round(float(np.mean(aucs)), 4),
                "auroc_std": round(float(np.std(aucs, ddof=1)), 4),
                "ood_fpr_at_95tpr_pct": round(float(np.mean(fpr95s)), 2),
            }

    # 4. Fall-Margin Gating Sweep (pooled 5-seed test: n=1,120, n_fall=160, n_nonfall=960)
    y_pool = np.concatenate([d["y_te"] for d in per_seed_data])
    pred_pool = np.concatenate([d["s_te"]["preds"] for d in per_seed_data])
    fm_pool = np.concatenate([d["s_te"]["fall_margin"] for d in per_seed_data])
    is_fall = (y_pool == FALL_CLS)
    n_fall = int(is_fall.sum())
    n_nonfall = int((~is_fall).sum())

    # Baseline argmax (no rejection)
    def eval_fall_gate(fire_mask, label, delta=None):
        tp = int((fire_mask & is_fall).sum())
        fp = int((fire_mask & ~is_fall).sum())
        tpr = tp / n_fall
        fpr = fp / n_nonfall
        return {
            "label": label,
            "delta": None if delta is None else round(float(delta), 3),
            "tp": tp, "n_fall": n_fall,
            "fp": fp, "n_nonfall": n_nonfall,
            "tpr_pct": round(tpr * 100.0, 2),
            "tpr_ci95_pct": wilson_ci(tp, n_fall),
            "fpr_pct": round(fpr * 100.0, 3),
            "fpr_ci95_pct": wilson_ci(fp, n_nonfall),
            "ppv_balanced_pct": round(bayes_ppv(tpr, fpr, PRIORS[0]) * 100.0, 2),
            "ppv_1e2_pct": round(bayes_ppv(tpr, fpr, PRIORS[1]) * 100.0, 2),
            "ppv_1e3_pct": round(bayes_ppv(tpr, fpr, PRIORS[2]) * 100.0, 2),
            "ppv_1e4_pct": round(bayes_ppv(tpr, fpr, PRIORS[3]) * 100.0, 2),
        }

    fall_margin_sweep = [eval_fall_gate(pred_pool == FALL_CLS, "argmax_default", delta=0.0)]
    for delta in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        fall_margin_sweep.append(eval_fall_gate(fm_pool > delta, f"margin>{delta:.1f}", delta=delta))

    # Also test inner-val-calibrated threshold achieving zero fall FP on inner_val (if reachable)
    tp_iv_all, fp_iv_all, fm_iv_list, y_iv_list = 0, 0, [], []
    iv_max_nonfall = []
    for d in per_seed_data:
        nf = d["s_iv"]["fall_margin"][d["y_iv"] != FALL_CLS]
        iv_max_nonfall.append(float(nf.max()))
    cal_delta = float(np.median(iv_max_nonfall))
    fall_margin_sweep.append(eval_fall_gate(fm_pool > cal_delta, "inner_val_0fp_median", delta=cal_delta))

    # 5. Energy-gated Fall alarm (fire fall iff argmax==fall AND neg_energy >= inner_val q-th quantile)
    energy_gated_fall = []
    for q in [0.05, 0.10, 0.15, 0.20, 0.30]:
        fire_list = []
        for d in per_seed_data:
            thr = float(np.quantile(d["s_iv"]["neg_energy"], q))
            fire_list.append((d["s_te"]["preds"] == FALL_CLS) & (d["s_te"]["neg_energy"] >= thr))
        energy_gated_fall.append(eval_fall_gate(np.concatenate(fire_list), f"energy_q{int(q*100):02d}"))

    # 6. Physical empty-room check note (signal amplitude std of static noise floor is separate from z-scored tensor)
    results = {
        "protocol": "5-seed audited CSIMultimodalNet (8-ch, zero retraining). Centroids fit on tr_idx, thresholds calibrated on inner_val, evaluated on untouched test (n=1,120 pooled, 160 falls, 960 non-falls).",
        "seeds": SEEDS,
        "risk_coverage": risk_coverage,
        "error_detection_auroc": error_det,
        "synthetic_ood_detection": ood_auroc,
        "fall_margin_sweep_pooled": fall_margin_sweep,
        "energy_gated_fall_pooled": energy_gated_fall,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Selective Classification (MSP vs Energy vs Cosine vs Maha) ===")
    for sk in score_keys:
        print(f"\n  [{sk}]")
        for r in risk_coverage[sk]:
            print(f"    Cov={r['actual_coverage_pct']:5.1f}% | Acc={r['sel_acc_mean']:5.2f}%±{r['sel_acc_std']:.2f}% | F1={r['sel_f1_mean']:5.2f}% | FallRec={r['sel_fall_rec_mean']:5.2f}% | FallPrec={r['sel_fall_prec_mean']:5.2f}%")

    print("\n=== Error-Detection AUROC ===")
    for sk, v in error_det.items():
        print(f"  {sk:12s}: {v['auroc_mean']:.4f} ± {v['auroc_std']:.4f}")

    print("\n=== Synthetic OOD Detection AUROC (FPR@95%TPR) ===")
    for oname in ood_names:
        parts = [f"{sk}={ood_auroc[oname][sk]['auroc_mean']:.4f}({ood_auroc[oname][sk]['ood_fpr_at_95tpr_pct']:.1f}%)" for sk in score_keys]
        print(f"  {oname:24s}: " + " | ".join(parts))

    print("\n=== Fall-Margin Rejection & Class-Prior PPV (Pooled n=1,120; 160 falls) ===")
    for r in fall_margin_sweep:
        print(f"  {r['label']:22s} | TP={r['tp']:3d}/160 ({r['tpr_pct']:5.2f}%) | FP={r['fp']:2d}/960 ({r['fpr_pct']:5.3f}%) | PPV@1e-2={r['ppv_1e2_pct']:5.2f}% | PPV@1e-3={r['ppv_1e3_pct']:5.2f}% | PPV@1e-4={r['ppv_1e4_pct']:5.2f}%")

    print("\n=== Energy-Gated Fall Alarm (Pooled n=1,120; 160 falls) ===")
    for r in energy_gated_fall:
        print(f"  {r['label']:22s} | TP={r['tp']:3d}/160 ({r['tpr_pct']:5.2f}%) | FP={r['fp']:2d}/960 ({r['fpr_pct']:5.3f}%) | PPV@1e-4={r['ppv_1e4_pct']:5.2f}%")

    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
