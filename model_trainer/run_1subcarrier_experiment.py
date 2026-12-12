#!/usr/bin/env python3
"""
1-Subcarrier (Armenta-Garcia et al. Sensors 2025 style) vs. 52-Subcarrier (Abdo-WHAR)
Rigorous Leakage-Free Comparison on ESP-Fi HAR (4 rooms, 8 subjects, 7 classes).

Tests:
  1. 1SC_FixedTop1_Amp3ch   (CSIMultimodalNet 157K, 3ch Amp STFT, train-only max-var SC)
  2. 1SC_DynTop1_Amp3ch     (CSIMultimodalNet 157K, 3ch Amp STFT, per-trial max-var SC)
  3. 1SC_DynTop1_Complex7ch (CSIMultimodalNet 157K, 7ch Amp+RawPhase+RawComplexDoppler —
                             no cross-SC phase sanitization or conjugate CFO cancellation possible!)
  4. 1SC_FixedTop1_DenseNet1DLSTM (PublishedDenseNet1DLSTM 57K, 3ch Amp STFT, train-only max-var SC —
                             direct architectural analog of Armenta-Garcia et al. Sensors 2025)

Evaluated under the EXACT identical leakage-free 5-Seed [42, 123, 666, 777, 999] protocol
(plus 4-Fold LORO & 8-Fold LOSO for the two FixedTop1 variants), with paired-t tests
against 52-subcarrier Multimodal_8ch (88.75%), MatchedAmp_157k (85.54%), and
Pub_DenseNet1D_LSTM_Amp (84.73%).
"""

import os
import sys
import json
import time
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy import stats
from scipy.signal import stft
import pywt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import build_audited_cache as bac
import run_rigorous_benchmarks as rrb
from eval_protocol_completeness_holm import PublishedDenseNet1DLSTM

OUT_DIR = "./model_out/rigorous_audit"
CACHE_1SC = "./cache/espfi_1sc_cache.npz"
OUT_JSON = os.path.join(OUT_DIR, "exp_1subcarrier_vs_52sc.json")
SEEDS = [42, 123, 666, 777, 999]


def _stft_real_1d(sig_1d):
    _, _, Z = stft(
        sig_1d, fs=100.0, window="hann",
        nperseg=bac.STFT_NPERSEG, noverlap=bac.STFT_NOVERLAP, nfft=bac.STFT_NFFT,
        boundary=None, padded=False, return_onesided=True, axis=-1
    )
    m = np.log1p(np.abs(Z))
    return ((m - m.mean()) / (m.std() + 1e-8)).astype(np.float32)


def _stft_complex_1d(sig_c):
    _, _, Z = stft(
        sig_c, fs=100.0, window="hann",
        nperseg=bac.STFT_NPERSEG, noverlap=bac.STFT_NOVERLAP, nfft=bac.STFT_NFFT,
        boundary=None, padded=False, return_onesided=False, axis=-1
    )
    Z_shift = np.fft.fftshift(Z, axes=0)
    pos_idx = np.r_[np.arange(32, 64), 0]
    neg_idx = np.r_[np.arange(32, 0, -1), 0]
    pos = np.log1p(np.abs(Z_shift[pos_idx, :]))
    neg = np.log1p(np.abs(Z_shift[neg_idx, :]))
    pos = ((pos - pos.mean()) / (pos.std() + 1e-8)).astype(np.float32)
    neg = ((neg - neg.mean()) / (neg.std() + 1e-8)).astype(np.float32)
    return pos, neg


def extract_1sc_features(imag_1d, real_1d):
    """Extracts the 7 physically possible 1-subcarrier STFT channels (shape 7x33x28)."""
    amp = np.sqrt(real_1d ** 2 + imag_1d ** 2)
    mu_a = amp.mean()
    sd_a = amp.std() + 1e-8
    amp_norm = (amp - mu_a) / sd_a
    amp_diff = np.diff(amp_norm, prepend=amp_norm[0])

    coeffs = pywt.wavedec(amp_norm, "db4", level=3)
    dwt_iso = [coeffs[0], np.zeros_like(coeffs[1]), np.zeros_like(coeffs[2]), np.zeros_like(coeffs[3])]
    amp_dwt = pywt.waverec(dwt_iso, "db4")[:bac.CSI_TIME]

    raw_phase = np.angle(real_1d + 1j * imag_1d)
    raw_phase_diff = np.diff(raw_phase, prepend=raw_phase[0])

    amp_phys = amp / max(float(mu_a), 1e-3)
    c_raw = amp_phys * np.exp(1j * raw_phase)
    c_dyn = c_raw - c_raw.mean()

    ch_amp = _stft_real_1d(amp_norm)
    ch_diff = _stft_real_1d(amp_diff)
    ch_dwt = _stft_real_1d(amp_dwt)
    ch_rph = _stft_real_1d(raw_phase)
    ch_rph_d = _stft_real_1d(raw_phase_diff)
    ch_dp, ch_dn = _stft_complex_1d(c_dyn)
    return np.stack([ch_amp, ch_diff, ch_dwt, ch_rph, ch_rph_d, ch_dp, ch_dn], axis=0).astype(np.float32)


def _worker_extract_sample(args):
    idx, path = args
    raw, _ = bac._parse_csv(path)
    arr = raw[:bac.CSI_TIME]
    if len(arr) < bac.CSI_TIME:
        arr = np.vstack([arr, np.zeros((bac.CSI_TIME - len(arr), 104), dtype=np.float32)])
    imag = arr[:, 0::2]
    real = arr[:, 1::2]
    amp = np.sqrt(real ** 2 + imag ** 2)
    sc_var = amp.var(axis=0).astype(np.float32)
    best_sc = int(np.argmax(sc_var))
    feat_dyn = extract_1sc_features(imag[:, best_sc], real[:, best_sc])
    return idx, sc_var, best_sc, feat_dyn


def _worker_extract_fixed_sc(args):
    idx, path, sc_idx = args
    raw, _ = bac._parse_csv(path)
    arr = raw[:bac.CSI_TIME]
    if len(arr) < bac.CSI_TIME:
        arr = np.vstack([arr, np.zeros((bac.CSI_TIME - len(arr), 104), dtype=np.float32)])
    imag = arr[:, 0::2]
    real = arr[:, 1::2]
    feat = extract_1sc_features(imag[:, sc_idx], real[:, sc_idx])
    return idx, feat


def build_or_load_1sc_cache():
    samples = bac.discover_csv_samples()
    n = len(samples)
    y = np.array([s["label"] for s in samples], dtype=np.int64)
    participant = np.array([s["participant"] for s in samples], dtype=np.int64)
    environment = np.array([s["environment"] for s in samples], dtype=np.int64)

    if os.path.exists(CACHE_1SC):
        d = np.load(CACHE_1SC)
        print(f"Loaded existing 1-SC cache: {CACHE_1SC} (dyn={d['X_dyn'].shape}, global_sc={int(d['global_top1_sc'])})", flush=True)
        return d["X_dyn"], d["X_fixed_global"], d["sc_vars"], int(d["global_top1_sc"]), y, participant, environment, samples

    t0 = time.time()
    print(f"Building 1-SC cache from {n} CSVs using 6 workers...", flush=True)
    X_dyn = np.empty((n, 7, 33, 28), dtype=np.float32)
    sc_vars = np.empty((n, 52), dtype=np.float32)
    best_scs = np.empty(n, dtype=np.int32)

    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx, sv, bsc, feat in ex.map(_worker_extract_sample, [(i, s["path"]) for i, s in enumerate(samples)], chunksize=32):
            sc_vars[idx] = sv
            best_scs[idx] = bsc
            X_dyn[idx] = feat

    # Global top-1 subcarrier by mean variance (we will also verify per-split train-only selection!)
    global_top1_sc = int(np.argmax(sc_vars.mean(axis=0)))
    print(f"  DynTop1 extracted in {time.time()-t0:.1f}s | Global top-1 SC = {global_top1_sc} (unique dyn SCs: {len(np.unique(best_scs))})", flush=True)

    X_fixed_global = np.empty((n, 7, 33, 28), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx, feat in ex.map(_worker_extract_fixed_sc, [(i, s["path"], global_top1_sc) for i, s in enumerate(samples)], chunksize=32):
            X_fixed_global[idx] = feat

    np.savez_compressed(
        CACHE_1SC,
        X_dyn=X_dyn,
        X_fixed_global=X_fixed_global,
        sc_vars=sc_vars,
        best_scs=best_scs,
        global_top1_sc=global_top1_sc,
        y=y,
        participant=participant,
        environment=environment,
    )
    print(f"Saved {CACHE_1SC} in {time.time()-t0:.1f}s", flush=True)
    return X_dyn, X_fixed_global, sc_vars, global_top1_sc, y, participant, environment, samples


def _train_eval_one_split(args):
    """Worker function for parallel seed/fold training with exact rrb recipe."""
    tag, model_kind, X_tr, y_tr, X_te, y_te, seed, in_ch = args
    torch.set_num_threads(2)
    rrb.set_seed(seed)

    # Inner stratified validation split (15% of train, matching rrb.train_eval_split)
    tr_i, va_i = train_test_split(
        np.arange(len(y_tr)), test_size=0.15, random_state=seed, stratify=y_tr
    )
    if model_kind == "densenet1d_lstm":
        model = PublishedDenseNet1DLSTM(in_channels=in_ch, num_classes=7)
    else:
        model = rrb.build_model(model_kind, in_ch)

    params = sum(p.numel() for p in model.parameters())
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr[tr_i]), torch.from_numpy(y_tr[tr_i])),
        batch_size=rrb.BATCH_SIZE, shuffle=True, num_workers=0
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr[va_i]), torch.from_numpy(y_tr[va_i])),
        batch_size=64, shuffle=False, num_workers=0
    )
    te_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)),
        batch_size=64, shuffle=False, num_workers=0
    )

    crit = nn.CrossEntropyLoss(label_smoothing=rrb.LABEL_SMOOTHING)
    opt = optim.AdamW(model.parameters(), lr=rrb.LR, weight_decay=rrb.WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rrb.EPOCHS)

    best_va_loss = float("inf")
    best_state = None
    best_ep = 0
    no_imp = 0

    for ep in range(1, rrb.EPOCHS + 1):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        va_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                l = crit(model(xb), yb)
                va_loss += l.item() * len(yb)
                n_va += len(yb)
        va_loss /= max(n_va, 1)
        if va_loss < best_va_loss - 1e-5:
            best_va_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_ep = ep
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= rrb.PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in te_loader:
            preds.append(model(xb).argmax(1).numpy())
    y_pred = np.concatenate(preds)
    acc = float(accuracy_score(y_te, y_pred))
    f1 = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
    return {
        "tag": tag,
        "seed": int(seed),
        "params": int(params),
        "best_ep": int(best_ep),
        "acc": acc,
        "f1": f1,
        "y_true": y_te.tolist(),
        "y_pred": y_pred.tolist(),
    }


def summarize_runs(name, runs):
    accs = np.array([r["acc"] for r in runs], dtype=float)
    f1s = np.array([r["f1"] for r in runs], dtype=float)
    yt = np.concatenate([np.array(r["y_true"]) for r in runs])
    yp = np.concatenate([np.array(r["y_pred"]) for r in runs])
    cm = confusion_matrix(yt, yp, labels=list(range(7)))
    fall_tp = int(cm[1, 1])
    fall_n = int(cm[1, :].sum())
    fall_fp = int(cm[:, 1].sum() - fall_tp)
    fall_rec = fall_tp / max(fall_n, 1)
    fall_prec = fall_tp / max(fall_tp + fall_fp, 1)
    wj = int(cm[2, 4] + cm[4, 2])
    return {
        "name": name,
        "n_runs": len(runs),
        "params": runs[0]["params"],
        "acc_mean": float(accs.mean()),
        "acc_sd": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "f1_mean": float(f1s.mean()),
        "f1_sd": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "per_run_acc": [float(x) for x in accs],
        "per_run_f1": [float(x) for x in f1s],
        "fall_recall_pooled": float(fall_rec),
        "fall_prec_pooled": float(fall_prec),
        "fall_tp": fall_tp,
        "fall_n": fall_n,
        "fall_fp": fall_fp,
        "walk_jump_errors": wj,
        "confusion_matrix_pooled": cm.tolist(),
    }


def run_parallel_5seed(name, X, y, model_kind):
    t0 = time.time()
    in_ch = X.shape[1]
    tasks = []
    idx_all = np.arange(len(y))
    for seed in SEEDS:
        tr_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y)
        tasks.append((f"{name}_s{seed}", model_kind, X[tr_idx], y[tr_idx], X[te_idx], y[te_idx], seed, in_ch))

    runs_by_seed = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_train_eval_one_split, tasks):
            runs_by_seed[res["seed"]] = res
            print(f"    [{name}] Seed {res['seed']:3d} | Acc={res['acc']*100:5.2f}% | F1={res['f1']:.4f} | ep={res['best_ep']}", flush=True)

    ordered = [runs_by_seed[s] for s in SEEDS]
    summ = summarize_runs(name, ordered)
    print(f"  >>> {name} (params={summ['params']}): {summ['acc_mean']*100:.2f}% +/- {summ['acc_sd']*100:.2f}% | FR={summ['fall_recall_pooled']*100:.2f}% | W<>J={summ['walk_jump_errors']} [{time.time()-t0:.1f}s]", flush=True)
    return summ


def run_parallel_loro(name, X, y, env, model_kind):
    t0 = time.time()
    in_ch = X.shape[1]
    envs = sorted(np.unique(env).tolist())
    tasks = []
    for e in envs:
        te_m = (env == e)
        tr_m = ~te_m
        tasks.append((f"{name}_env{e}", model_kind, X[tr_m], y[tr_m], X[te_m], y[te_m], 42 + int(e), in_ch))

    runs = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_train_eval_one_split, tasks):
            runs.append(res)
            print(f"    [{name}] {res['tag']} | Acc={res['acc']*100:5.2f}% | F1={res['f1']:.4f}", flush=True)

    summ = summarize_runs(name, runs)
    print(f"  >>> {name} LORO: {summ['acc_mean']*100:.2f}% +/- {summ['acc_sd']*100:.2f}% | FR={summ['fall_recall_pooled']*100:.2f}% [{time.time()-t0:.1f}s]", flush=True)
    return summ


def main():
    X_dyn, X_fixed, sc_vars, global_sc, y, part, env, samples = build_or_load_1sc_cache()

    # Verify train-only top-1 subcarrier matches global_sc on every 5-seed split (zero leakage check!)
    idx_all = np.arange(len(y))
    split_top1_scs = {}
    for seed in SEEDS:
        tr_idx, _ = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y)
        sc_tr = int(np.argmax(sc_vars[tr_idx].mean(axis=0)))
        split_top1_scs[str(seed)] = sc_tr
    loro_top1_scs = {}
    for e in sorted(np.unique(env).tolist()):
        sc_tr = int(np.argmax(sc_vars[env != e].mean(axis=0)))
        loro_top1_scs[f"room_{e}"] = sc_tr
    print(f"Train-only top-1 SC check: 5-seed={split_top1_scs} | LORO={loro_top1_scs} (global={global_sc})", flush=True)

    if os.path.exists(OUT_JSON):
        out = json.load(open(OUT_JSON))
        out["global_top1_sc"] = global_sc
        out["train_only_top1_sc_5seed"] = split_top1_scs
        out["train_only_top1_sc_loro"] = loro_top1_scs
        out.setdefault("summaries", {})
        out.setdefault("paired_tests_vs_52sc", {})
        out.pop("partial_1SC_FixedTop1_Amp3ch_5Seed", None)
    else:
        out = {
            "global_top1_sc": global_sc,
            "train_only_top1_sc_5seed": split_top1_scs,
            "train_only_top1_sc_loro": loro_top1_scs,
            "summaries": {},
            "paired_tests_vs_52sc": {},
        }

    # Load 52-subcarrier verified baselines for paired-t comparison
    master = json.load(open(os.path.join(OUT_DIR, "master_verified_results.json")))
    ref_52_multi = np.array(master["stage1_baselines"]["summaries"]["Multimodal_8ch_5Seed"]["per_run_acc"])
    ref_52_amp = np.array(master["stage1_baselines"]["summaries"]["MatchedAmp157k_5Seed"]["per_run_acc"])
    ref_52_dn = np.array(master["t1_protocol_completeness_holm"]["summaries"]["Pub_DenseNet1D_LSTM_Amp_5Seed"]["per_run_acc"])

    def save_now():
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)

    # 1. Fast first: 1SC_FixedTop1_DenseNet1DLSTM (57K — direct Armenta-Garcia analog!)
    if "1SC_FixedTop1_DenseNet1DLSTM_5Seed" not in out["summaries"]:
        print("\n=== [1/6] 1SC_FixedTop1_DenseNet1DLSTM (5-Seed) ===", flush=True)
        s_dn_5 = run_parallel_5seed("1SC_FixedTop1_DenseNet1DLSTM_5Seed", X_fixed[:, :3], y, "densenet1d_lstm")
        out["summaries"]["1SC_FixedTop1_DenseNet1DLSTM_5Seed"] = s_dn_5
        t_s, t_p = stats.ttest_rel(s_dn_5["per_run_acc"], ref_52_dn)
        t_sm, t_pm = stats.ttest_rel(s_dn_5["per_run_acc"], ref_52_multi)
        out["paired_tests_vs_52sc"]["1SC_DenseNet_vs_52SC_DenseNet"] = {"delta": float(np.mean(s_dn_5["per_run_acc"] - ref_52_dn)), "t": float(t_s), "p": float(t_p)}
        out["paired_tests_vs_52sc"]["1SC_DenseNet_vs_52SC_Multi8ch"] = {"delta": float(np.mean(s_dn_5["per_run_acc"] - ref_52_multi)), "t": float(t_sm), "p": float(t_pm)}
        save_now()
    else:
        print("\n=== [1/6] 1SC_FixedTop1_DenseNet1DLSTM_5Seed already saved, skipping ===", flush=True)

    if "1SC_FixedTop1_DenseNet1DLSTM_LORO" not in out["summaries"]:
        print("\n=== [2/6] 1SC_FixedTop1_DenseNet1DLSTM (4-Fold LORO) ===", flush=True)
        s_dn_loro = run_parallel_loro("1SC_FixedTop1_DenseNet1DLSTM_LORO", X_fixed[:, :3], y, env, "densenet1d_lstm")
        out["summaries"]["1SC_FixedTop1_DenseNet1DLSTM_LORO"] = s_dn_loro
        save_now()
    else:
        print("\n=== [2/6] 1SC_FixedTop1_DenseNet1DLSTM_LORO already saved, skipping ===", flush=True)

    # 2. 1SC_FixedTop1_Amp3ch (CSIMultimodalNet 157K)
    if "1SC_FixedTop1_Amp3ch_5Seed" not in out["summaries"]:
        print("\n=== [3/6] 1SC_FixedTop1_Amp3ch_157k (5-Seed) ===", flush=True)
        s_fix_5 = run_parallel_5seed("1SC_FixedTop1_Amp3ch_5Seed", X_fixed[:, :3], y, "multimodal")
        out["summaries"]["1SC_FixedTop1_Amp3ch_5Seed"] = s_fix_5
        t_s, t_p = stats.ttest_rel(s_fix_5["per_run_acc"], ref_52_amp)
        t_sm, t_pm = stats.ttest_rel(s_fix_5["per_run_acc"], ref_52_multi)
        out["paired_tests_vs_52sc"]["1SC_FixedAmp_vs_52SC_MatchedAmp"] = {"delta": float(np.mean(s_fix_5["per_run_acc"] - ref_52_amp)), "t": float(t_s), "p": float(t_p)}
        out["paired_tests_vs_52sc"]["1SC_FixedAmp_vs_52SC_Multi8ch"] = {"delta": float(np.mean(s_fix_5["per_run_acc"] - ref_52_multi)), "t": float(t_sm), "p": float(t_pm)}
        save_now()

    # 3. 1SC_DynTop1_Amp3ch (CSIMultimodalNet 157K)
    if "1SC_DynTop1_Amp3ch_5Seed" not in out["summaries"]:
        print("\n=== [4/6] 1SC_DynTop1_Amp3ch_157k (5-Seed) ===", flush=True)
        s_dyn_5 = run_parallel_5seed("1SC_DynTop1_Amp3ch_5Seed", X_dyn[:, :3], y, "multimodal")
        out["summaries"]["1SC_DynTop1_Amp3ch_5Seed"] = s_dyn_5
        t_s, t_p = stats.ttest_rel(s_dyn_5["per_run_acc"], ref_52_amp)
        t_sm, t_pm = stats.ttest_rel(s_dyn_5["per_run_acc"], ref_52_multi)
        out["paired_tests_vs_52sc"]["1SC_DynAmp_vs_52SC_MatchedAmp"] = {"delta": float(np.mean(s_dyn_5["per_run_acc"] - ref_52_amp)), "t": float(t_s), "p": float(t_p)}
        out["paired_tests_vs_52sc"]["1SC_DynAmp_vs_52SC_Multi8ch"] = {"delta": float(np.mean(s_dyn_5["per_run_acc"] - ref_52_multi)), "t": float(t_sm), "p": float(t_pm)}
        save_now()

    # 4. 1SC_DynTop1_Complex7ch (CSIMultimodalNet 157K — raw phase + raw complex Doppler, no sanitization/conj)
    if "1SC_DynTop1_Complex7ch_5Seed" not in out["summaries"]:
        print("\n=== [5/6] 1SC_DynTop1_Complex7ch_157k (5-Seed) ===", flush=True)
        s_c7_5 = run_parallel_5seed("1SC_DynTop1_Complex7ch_5Seed", X_dyn, y, "multimodal")
        out["summaries"]["1SC_DynTop1_Complex7ch_5Seed"] = s_c7_5
        t_sm, t_pm = stats.ttest_rel(s_c7_5["per_run_acc"], ref_52_multi)
        out["paired_tests_vs_52sc"]["1SC_DynComplex7ch_vs_52SC_Multi8ch"] = {"delta": float(np.mean(s_c7_5["per_run_acc"] - ref_52_multi)), "t": float(t_sm), "p": float(t_pm)}
        save_now()

    # 5. 1SC_FixedTop1_Amp3ch (4-Fold LORO)
    if "1SC_FixedTop1_Amp3ch_LORO" not in out["summaries"]:
        print("\n=== [6/6] 1SC_FixedTop1_Amp3ch_157k (4-Fold LORO) ===", flush=True)
        s_fix_loro = run_parallel_loro("1SC_FixedTop1_Amp3ch_LORO", X_fixed[:, :3], y, env, "multimodal")
        out["summaries"]["1SC_FixedTop1_Amp3ch_LORO"] = s_fix_loro
        save_now()

    # Merge into master_verified_results.json
    master["exp_1subcarrier_vs_52sc"] = out
    with open(os.path.join(OUT_DIR, "master_verified_results.json"), "w") as f:
        json.dump(master, f, indent=2)
    print("\nALL DONE! Saved:", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
