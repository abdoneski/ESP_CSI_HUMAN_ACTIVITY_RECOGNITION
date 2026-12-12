#!/usr/bin/env python3
"""
Tier 1.1: Shortcut Check (Metadata-Only Classifiers) & Label-Shuffle Control.
Checks whether ESP-Fi activity classes can be predicted from non-CSI metadata
(packet counts, trial duration, inter-packet timestamp gaps, RSSI/gain stats)
and verifies CSIMultimodalNet drops to chance (~14.29%) under shuffled training labels.
"""

import os
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score

from build_audited_cache import discover_csv_samples, MAIN_CACHE

OUT_JSON = "./model_out/rigorous_audit/t1_shortcut_and_shuffle.json"
SEEDS = [42, 123, 666, 777, 999]


def _extract_meta_worker(sample):
    path = sample["path"]
    local_ts = []
    rssi = []
    agc = []
    fft_g = []
    n_valid = 0
    with open(path, "r", buffering=65536) as f:
        header = f.readline()
        for line in f:
            si = line.find("[")
            if si < 0:
                continue
            prefix = line[:si].split(",")
            if len(prefix) < 28:
                continue
            n_valid += 1
            try:
                rssi.append(float(prefix[6]))
            except ValueError:
                pass
            try:
                local_ts.append(float(prefix[21]))
            except ValueError:
                pass
            try:
                agc.append(float(prefix[25]))
                fft_g.append(float(prefix[26]))
            except ValueError:
                pass

    lts = np.asarray(local_ts, dtype=np.float64)
    if len(lts) >= 2:
        dt_ms = np.diff(lts) / 1000.0
        dt_ms = dt_ms[(dt_ms >= 0.0) & (dt_ms < 5000.0)]
        dur_s = (lts[-1] - lts[0]) / 1e6 if lts[-1] >= lts[0] else len(lts) * 0.01
    else:
        dt_ms = np.array([10.0])
        dur_s = 9.5
    if len(dt_ms) == 0:
        dt_ms = np.array([10.0])

    # Timing-only features (9)
    f_timing = [
        float(n_valid),
        float(dur_s),
        float(np.mean(dt_ms)),
        float(np.std(dt_ms)),
        float(np.median(dt_ms)),
        float(np.percentile(dt_ms, 5)),
        float(np.percentile(dt_ms, 95)),
        float(np.max(dt_ms)),
        float(np.mean((dt_ms < 5.0) | (dt_ms > 15.0))),
    ]

    r_arr = np.asarray(rssi, dtype=np.float64) if len(rssi) > 0 else np.array([-50.0])
    a_arr = np.asarray(agc, dtype=np.float64) if len(agc) > 0 else np.array([0.0])
    fg_arr = np.asarray(fft_g, dtype=np.float64) if len(fft_g) > 0 else np.array([0.0])
    # RSSI + gain features (10)
    f_rssi_gain = [
        float(np.mean(r_arr)),
        float(np.std(r_arr)),
        float(np.min(r_arr)),
        float(np.max(r_arr)),
        float(np.percentile(r_arr, 10)),
        float(np.percentile(r_arr, 90)),
        float(np.mean(a_arr)),
        float(np.std(a_arr)),
        float(np.mean(fg_arr)),
        float(np.std(fg_arr)),
    ]
    return f_timing, f_rssi_gain


def eval_sklearn_suite(X_feat, y, participant, environment, tag):
    models = {
        "LogReg": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=s)),
        "RandomForest": lambda s: RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=-1),
        "MLP": lambda s: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=s)),
    }
    res = {}
    idx_all = np.arange(len(y))
    for mname, mfn in models.items():
        # 5-seed
        accs_5, f1s_5 = [], []
        for s in SEEDS:
            trval, te = train_test_split(idx_all, test_size=0.10, random_state=s, stratify=y)
            clf = mfn(s)
            clf.fit(X_feat[trval], y[trval])
            p = clf.predict(X_feat[te])
            accs_5.append(accuracy_score(y[te], p))
            f1s_5.append(f1_score(y[te], p, average="macro", zero_division=0))

        # LOSO 8-fold
        accs_loso = []
        for subj in np.unique(participant):
            te = np.where(participant == subj)[0]
            tr = np.where(participant != subj)[0]
            clf = mfn(666)
            clf.fit(X_feat[tr], y[tr])
            accs_loso.append(accuracy_score(y[te], clf.predict(X_feat[te])))

        # LORO 4-fold
        accs_loro = []
        for env in np.unique(environment):
            te = np.where(environment == env)[0]
            tr = np.where(environment != env)[0]
            clf = mfn(666)
            clf.fit(X_feat[tr], y[tr])
            accs_loro.append(accuracy_score(y[te], clf.predict(X_feat[te])))

        res[mname] = {
            "5seed_acc_mean": float(np.mean(accs_5)),
            "5seed_acc_sd": float(np.std(accs_5, ddof=1)),
            "5seed_f1_mean": float(np.mean(f1s_5)),
            "loso_acc_mean": float(np.mean(accs_loso)),
            "loso_acc_sd": float(np.std(accs_loso, ddof=1)),
            "loro_acc_mean": float(np.mean(accs_loro)),
            "loro_acc_sd": float(np.std(accs_loro, ddof=1)),
        }
        print(
            f"  [{tag:14s} | {mname:12s}] 5-Seed={np.mean(accs_5)*100:5.2f}±{np.std(accs_5,ddof=1)*100:4.2f}% | "
            f"LOSO={np.mean(accs_loso)*100:5.2f}±{np.std(accs_loso,ddof=1)*100:4.2f}% | "
            f"LORO={np.mean(accs_loro)*100:5.2f}±{np.std(accs_loro,ddof=1)*100:4.2f}%",
            flush=True
        )
    return res


def main():
    t0 = time.time()
    samples = discover_csv_samples("./ESP-Fi_dataset")
    print(f"Extracting metadata from {len(samples)} ESP-Fi CSVs...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_extract_meta_worker, samples, chunksize=40))

    X_timing = np.asarray([r[0] for r in rows], dtype=np.float32)
    X_rssi = np.asarray([r[1] for r in rows], dtype=np.float32)
    X_all_meta = np.hstack([X_timing, X_rssi])

    d11 = np.load(MAIN_CACHE)
    X11, y, participant, environment = d11["X"], d11["y"], d11["participant"], d11["environment"]
    assert len(y) == len(samples)

    out = {"chance_level": 1.0 / 7.0, "metadata_classifiers": {}, "label_shuffle_control": {}}
    print("\n=== 1. Metadata-Only Shortcut Classifiers (Chance = 14.29%) ===", flush=True)
    out["metadata_classifiers"]["timing_only_9f"] = eval_sklearn_suite(X_timing, y, participant, environment, "TimingOnly")
    out["metadata_classifiers"]["rssi_gain_only_10f"] = eval_sklearn_suite(X_rssi, y, participant, environment, "RSSI+Gain")
    out["metadata_classifiers"]["all_metadata_19f"] = eval_sklearn_suite(X_all_meta, y, participant, environment, "AllMeta")

    # 2. Label-shuffle control on CSIMultimodalNet (3 seeds [42, 666, 999])
    print("\n=== 2. Label-Shuffle Control on CSIMultimodalNet (3 Seeds) ===", flush=True)
    from run_rigorous_benchmarks import train_leakage_free
    idx_all = np.arange(len(y))
    shuf_accs, shuf_f1s = [], []
    for s in [42, 666, 999]:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=s, stratify=y)
        tr_idx, iv_idx = train_test_split(trval_idx, test_size=len(te_idx), random_state=s + 1000, stratify=y[trval_idx])
        rng = np.random.default_rng(s + 9999)
        y_tr_shuf = rng.permutation(y[tr_idx])
        y_iv_shuf = rng.permutation(y[iv_idx])
        res = train_leakage_free(
            X11[tr_idx, :8], y_tr_shuf,
            X11[iv_idx, :8], y_iv_shuf,
            X11[te_idx, :8], y[te_idx],
            arch_name="multimodal", seed=s, epochs=20, patience=10, verbose=False
        )
        shuf_accs.append(res["acc"])
        shuf_f1s.append(res["f1"])
        print(f"  Shuffle Seed {s:3d} | Real Test Acc={res['acc']*100:5.2f}% | F1={res['f1']:.4f}", flush=True)

    out["label_shuffle_control"] = {
        "seeds": [42, 666, 999],
        "per_seed_acc": [float(x) for x in shuf_accs],
        "acc_mean": float(np.mean(shuf_accs)),
        "acc_sd": float(np.std(shuf_accs, ddof=1)),
        "f1_mean": float(np.mean(shuf_f1s)),
    }
    print(f"  >>> Label-Shuffle Mean Acc = {np.mean(shuf_accs)*100:.2f}% ± {np.std(shuf_accs, ddof=1)*100:.2f}% (Chance = 14.29%)", flush=True)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done in {time.time()-t0:.1f}s] Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
