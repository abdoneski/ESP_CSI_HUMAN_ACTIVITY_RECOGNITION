#!/usr/bin/env python3
"""
Builds the audited, physically-verified multi-channel feature caches for ESP-Fi HAR:
  1. ./cache/espfi_audited_11ch_cache.npz
     Channels (all shape 33 x 28):
       0: Normalized Amplitude STFT
       1: Amplitude First-Difference STFT
       2: Amplitude DWT db4 Level-3 Approximation (cA3) STFT
       3: Linear-Sanitized Phase STFT
       4: Sanitized Phase Velocity STFT
       5: Symmetric Forward Micro-Doppler (+f_D) STFT [0 .. +50 Hz]
       6: Symmetric Backward Micro-Doppler (-f_D) STFT [0 .. -50 Hz]
       7: CFO-Free Raw Conjugate Cross-Product Doppler STFT (computed BEFORE sanitization)
       8: Raw Unsanitized Phase STFT (control)
       9: Raw Unsanitized Phase Temporal Diff STFT (control)
      10: Sanitized Conjugate Cross-Product STFT (control vs Ch 7)
  2. ./cache/espfi_resampled_8ch_cache.npz
     Identical Ch 0..7 extracted after linear temporal resampling of packets onto
     a strict 10.0 ms (100.0 Hz) uniform grid from CSV timestamps (jitter control).
"""

import os
import re
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import stft
import pywt

DATA_ROOT = "./ESP-Fi_dataset"
CACHE_DIR = "./cache"
MAIN_CACHE = os.path.join(CACHE_DIR, "espfi_audited_11ch_cache.npz")
RESAMPLED_CACHE = os.path.join(CACHE_DIR, "espfi_resampled_8ch_cache.npz")
POLAR_RESAMPLED_CACHE = os.path.join(CACHE_DIR, "espfi_polar_resampled_8ch_cache.npz")

CSI_TIME = 950
CSI_SUBCARRIERS = 52
STFT_NPERSEG = 64
STFT_NOVERLAP = 32
STFT_NFFT = 64

ACTIVITIES = {
    1: "run",
    2: "fall",
    3: "walk",
    4: "turn",
    5: "jump",
    6: "squat",
    7: "arm_wave",
}
_FILENAME_RE = re.compile(r"^(\d+)-(\d+)-(\d+)-(\d+)\.csv$")


def discover_csv_samples(data_root=DATA_ROOT):
    samples = []
    for env_dir in sorted(os.listdir(data_root)):
        env_path = os.path.join(data_root, env_dir)
        if not os.path.isdir(env_path):
            continue
        csv_dir = os.path.join(env_path, "csv")
        if not os.path.isdir(csv_dir):
            continue
        for fname in sorted(os.listdir(csv_dir)):
            m = _FILENAME_RE.match(fname)
            if not m:
                continue
            env, participant, activity, trial = map(int, m.groups())
            if activity not in ACTIVITIES:
                continue
            samples.append({
                "path": os.path.join(csv_dir, fname),
                "label": activity - 1,
                "environment": env,
                "participant": participant,
                "activity": activity,
                "trial": trial,
            })
    return samples


def _parse_csv(csv_path):
    rows = []
    ts_sec = []
    with open(csv_path, "r", buffering=65536) as f:
        for line in f:
            si = line.find("[")
            ei = line.rfind("]")
            if si != -1 and ei != -1:
                vals = [int(x) for x in line[si + 1:ei].split(",")]
                if len(vals) == 104:
                    rows.append(vals)
                    c1 = line.find(",")
                    c2 = line.find(",", c1 + 1)
                    c3 = line.find(",", c2 + 1)
                    if c2 != -1 and c3 != -1:
                        ts_str = line[c2 + 1:c3].strip()
                        sp = ts_str.find(" ")
                        if sp != -1:
                            hms = ts_str[sp + 1:].split(":")
                            if len(hms) == 3:
                                try:
                                    sec = int(hms[0]) * 3600 + int(hms[1]) * 60 + float(hms[2])
                                    ts_sec.append(sec)
                                except ValueError:
                                    ts_sec.append(np.nan)
    return np.array(rows, dtype=np.float32), np.array(ts_sec, dtype=np.float64)


def _stft_real(sig):
    _, _, Z = stft(
        sig.T, fs=100.0, window="hann",
        nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP, nfft=STFT_NFFT,
        boundary=None, padded=False, return_onesided=True, axis=-1
    )
    m = np.log1p(np.abs(Z).mean(axis=0))
    return ((m - m.mean()) / (m.std() + 1e-8)).astype(np.float32)


def _stft_complex_symmetric(sig_complex):
    _, _, Z = stft(
        sig_complex.T, fs=100.0, window="hann",
        nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP, nfft=STFT_NFFT,
        boundary=None, padded=False, return_onesided=False, axis=-1
    )
    Z_shift = np.fft.fftshift(Z, axes=1)
    # Symmetric 33-bin grids: [0 Hz, 1.5625, ..., 48.4375, +-50 Hz]
    pos_idx = np.r_[np.arange(32, 64), 0]
    neg_idx = np.r_[np.arange(32, 0, -1), 0]
    abs_pos = np.abs(Z_shift[:, pos_idx, :]).mean(axis=0)
    abs_neg = np.abs(Z_shift[:, neg_idx, :]).mean(axis=0)
    pos = np.log1p(abs_pos)
    neg = np.log1p(abs_neg)
    pos = ((pos - pos.mean()) / (pos.std() + 1e-8)).astype(np.float32)
    neg = ((neg - neg.mean()) / (neg.std() + 1e-8)).astype(np.float32)
    bi_mag = np.log1p(0.5 * (abs_pos + abs_neg))
    bi_mag = ((bi_mag - bi_mag.mean()) / (bi_mag.std() + 1e-8)).astype(np.float32)
    return pos, neg, bi_mag


def extract_features_from_iq(imag, real, include_controls=True):
    # --- 1. Amplitude ---
    amp = np.sqrt(real ** 2 + imag ** 2)
    mu_a = amp.mean(axis=0, keepdims=True)
    sd_a = amp.std(axis=0, keepdims=True) + 1e-8
    amp_norm = (amp - mu_a) / sd_a
    amp_diff = np.diff(amp_norm, axis=0, prepend=amp_norm[0:1])

    # Wavelet DWT Level-3 Approximation (cA3, db4)
    coeffs = pywt.wavedec(amp_norm, "db4", level=3, axis=0)
    dwt_iso = [coeffs[0], np.zeros_like(coeffs[1]), np.zeros_like(coeffs[2]), np.zeros_like(coeffs[3])]
    amp_dwt_cA3 = pywt.waverec(dwt_iso, "db4", axis=0)[:CSI_TIME]

    # --- 2. Phase Sanitization ---
    raw_phase = np.angle(real + 1j * imag)
    phase_unwrapped = np.unwrap(raw_phase, axis=1)
    k = np.arange(CSI_SUBCARRIERS, dtype=np.float32) - (CSI_SUBCARRIERS - 1) / 2.0
    denom = np.sum(k ** 2)
    slope = np.sum(
        k * (phase_unwrapped - phase_unwrapped.mean(axis=1, keepdims=True)),
        axis=1, keepdims=True
    ) / denom
    phase_san = phase_unwrapped - (slope * k + phase_unwrapped.mean(axis=1, keepdims=True))
    phase_san_diff = np.diff(phase_san, axis=0, prepend=phase_san[0:1])

    # --- 3. Doppler & CFO-Free Raw Conjugate Product ---
    # Guarded strictly positive amplitude scaling
    amp_physical = amp / np.maximum(mu_a, 1e-3)
    complex_san = amp_physical * np.exp(1j * phase_san)
    complex_dyn = complex_san - complex_san.mean(axis=0, keepdims=True)

    # Genuine algebraic CFO-cancelling conjugate product on RAW complex CSI BEFORE sanitization:
    complex_raw = amp_physical * np.exp(1j * raw_phase)
    conj_raw = complex_raw[:, 1:] * np.conj(complex_raw[:, :-1])
    conj_raw_dyn = conj_raw - conj_raw.mean(axis=0, keepdims=True)

    ch_amp = _stft_real(amp_norm)
    ch_amp_diff = _stft_real(amp_diff)
    ch_amp_dwt = _stft_real(amp_dwt_cA3)
    ch_phase_san = _stft_real(phase_san)
    ch_phase_san_diff = _stft_real(phase_san_diff)
    ch_dop_pos, ch_dop_neg, _ = _stft_complex_symmetric(complex_dyn)
    _, _, ch_conj_raw_dop = _stft_complex_symmetric(conj_raw_dyn)

    channels = [
        ch_amp, ch_amp_diff, ch_amp_dwt,
        ch_phase_san, ch_phase_san_diff,
        ch_dop_pos, ch_dop_neg, ch_conj_raw_dop
    ]

    if include_controls:
        raw_phase_diff = np.diff(raw_phase, axis=0, prepend=raw_phase[0:1])
        ch_phase_raw = _stft_real(raw_phase)
        ch_phase_raw_diff = _stft_real(raw_phase_diff)
        conj_san = complex_san[:, 1:] * np.conj(complex_san[:, :-1])
        conj_san_dyn = conj_san - conj_san.mean(axis=0, keepdims=True)
        _, _, ch_conj_san_dop = _stft_complex_symmetric(conj_san_dyn)
        channels.extend([ch_phase_raw, ch_phase_raw_diff, ch_conj_san_dop])

    return np.stack(channels, axis=0).astype(np.float32)


def _resample_uniform_iq(raw_all, ts_sec):
    """Interpolates I/Q subcarriers onto uniform 10 ms (100 Hz) grid over [t0, t0 + 9.49s]."""
    valid = np.isfinite(ts_sec)
    if np.sum(valid) < 100 or len(raw_all) < 100:
        arr = raw_all[:CSI_TIME]
        if len(arr) < CSI_TIME:
            arr = np.vstack([arr, np.zeros((CSI_TIME - len(arr), 104), dtype=np.float32)])
        return arr[:, 0::2], arr[:, 1::2]

    t_rel = ts_sec[valid] - ts_sec[valid][0]
    # Handle midnight wrap if negative jumps
    dt = np.diff(t_rel, prepend=0.0)
    dt = np.where(dt < 0, 0.01, dt)
    t_mono = np.cumsum(dt)
    # Deduplicate timestamps slightly so np.interp works monotonically
    t_mono = t_mono + np.arange(len(t_mono)) * 1e-6

    imag_raw = raw_all[valid, 0::2]
    real_raw = raw_all[valid, 1::2]
    t_grid = np.arange(CSI_TIME, dtype=np.float64) * 0.01  # 0.00 .. 9.49s

    imag_u = np.empty((CSI_TIME, CSI_SUBCARRIERS), dtype=np.float32)
    real_u = np.empty((CSI_TIME, CSI_SUBCARRIERS), dtype=np.float32)
    for sc in range(CSI_SUBCARRIERS):
        imag_u[:, sc] = np.interp(t_grid, t_mono, imag_raw[:, sc])
        real_u[:, sc] = np.interp(t_grid, t_mono, real_raw[:, sc])
    return imag_u, real_u


def extract_features_polar_resampled(raw_all, ts_sec):
    """Interpolates CFO-invariant physical signals (|H|, sanitized phase, raw conj-product) onto 10 ms grid."""
    valid = np.isfinite(ts_sec)
    if np.sum(valid) < 100 or len(raw_all) < 100:
        arr = raw_all[:CSI_TIME]
        if len(arr) < CSI_TIME:
            arr = np.vstack([arr, np.zeros((CSI_TIME - len(arr), 104), dtype=np.float32)])
        return extract_features_from_iq(arr[:, 0::2], arr[:, 1::2], include_controls=False)

    t_rel = ts_sec[valid] - ts_sec[valid][0]
    dt = np.diff(t_rel, prepend=0.0)
    dt = np.where(dt < 0, 0.01, dt)
    t_mono = np.cumsum(dt) + np.arange(len(dt)) * 1e-6

    imag_raw = raw_all[valid, 0::2].astype(np.float32)
    real_raw = raw_all[valid, 1::2].astype(np.float32)
    amp0 = np.sqrt(real_raw ** 2 + imag_raw ** 2)
    rph0 = np.angle(real_raw + 1j * imag_raw)
    ph_unw = np.unwrap(rph0, axis=1)
    k = np.arange(CSI_SUBCARRIERS, dtype=np.float32) - (CSI_SUBCARRIERS - 1) / 2.0
    slope = np.sum(k * (ph_unw - ph_unw.mean(axis=1, keepdims=True)), axis=1, keepdims=True) / np.sum(k ** 2)
    ph_san0 = ph_unw - (slope * k + ph_unw.mean(axis=1, keepdims=True))

    mu0 = amp0.mean(axis=0, keepdims=True)
    comp_raw0 = (amp0 / np.maximum(mu0, 1e-3)) * np.exp(1j * rph0)
    conj0 = comp_raw0[:, 1:] * np.conj(comp_raw0[:, :-1])

    t_grid = np.arange(CSI_TIME, dtype=np.float64) * 0.01
    amp_u = np.column_stack([np.interp(t_grid, t_mono, amp0[:, s]) for s in range(CSI_SUBCARRIERS)]).astype(np.float32)
    ph_u = np.column_stack([np.interp(t_grid, t_mono, ph_san0[:, s]) for s in range(CSI_SUBCARRIERS)]).astype(np.float32)
    conj_u = np.column_stack([
        np.interp(t_grid, t_mono, conj0[:, s].real) + 1j * np.interp(t_grid, t_mono, conj0[:, s].imag)
        for s in range(CSI_SUBCARRIERS - 1)
    ])

    mu_a = amp_u.mean(axis=0, keepdims=True)
    sd_a = amp_u.std(axis=0, keepdims=True) + 1e-8
    amp_norm = (amp_u - mu_a) / sd_a
    amp_diff = np.diff(amp_norm, axis=0, prepend=amp_norm[0:1])

    coeffs = pywt.wavedec(amp_norm, "db4", level=3, axis=0)
    dwt_iso = [coeffs[0], np.zeros_like(coeffs[1]), np.zeros_like(coeffs[2]), np.zeros_like(coeffs[3])]
    amp_dwt_cA3 = pywt.waverec(dwt_iso, "db4", axis=0)[:CSI_TIME]

    ph_diff = np.diff(ph_u, axis=0, prepend=ph_u[0:1])
    amp_physical = amp_u / np.maximum(mu_a, 1e-3)
    complex_san = amp_physical * np.exp(1j * ph_u)
    complex_dyn = complex_san - complex_san.mean(axis=0, keepdims=True)
    conj_dyn = conj_u - conj_u.mean(axis=0, keepdims=True)

    ch_dop_pos, ch_dop_neg, _ = _stft_complex_symmetric(complex_dyn)
    _, _, ch_conj_dop = _stft_complex_symmetric(conj_dyn)
    return np.stack([
        _stft_real(amp_norm),
        _stft_real(amp_diff),
        _stft_real(amp_dwt_cA3),
        _stft_real(ph_u),
        _stft_real(ph_diff),
        ch_dop_pos,
        ch_dop_neg,
        ch_conj_dop,
    ], axis=0).astype(np.float32)


def _worker_polar(item):
    idx, sample = item
    raw_all, ts_sec = _parse_csv(sample["path"])
    return idx, extract_features_polar_resampled(raw_all, ts_sec), sample["label"], sample["participant"], sample["environment"], sample["activity"], sample["trial"]


def _worker(item):
    idx, sample = item
    raw_all, ts_sec = _parse_csv(sample["path"])

    arr = raw_all[:CSI_TIME]
    if len(arr) < CSI_TIME:
        arr = np.vstack([arr, np.zeros((CSI_TIME - len(arr), 104), dtype=np.float32)])
    t_11ch = extract_features_from_iq(arr[:, 0::2], arr[:, 1::2], include_controls=True)

    imag_u, real_u = _resample_uniform_iq(raw_all, ts_sec)
    t_res_8ch = extract_features_from_iq(imag_u, real_u, include_controls=False)

    return idx, t_11ch, t_res_8ch, sample["label"], sample["participant"], sample["environment"], sample["activity"], sample["trial"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--polar-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    samples = discover_csv_samples(DATA_ROOT)
    t0 = time.time()

    if args.polar_only:
        print(f"[cache] Building polar CFO-invariant uniform 100 Hz 8ch cache for {len(samples)} trials ...", flush=True)
        tasks = list(enumerate(samples))
        res_p = [None] * len(samples)
        labels = np.zeros(len(samples), dtype=np.int64)
        part = np.zeros(len(samples), dtype=np.int32)
        env = np.zeros(len(samples), dtype=np.int32)
        act = np.zeros(len(samples), dtype=np.int32)
        trial = np.zeros(len(samples), dtype=np.int32)
        with ProcessPoolExecutor(max_workers=8) as ex:
            for idx, tp, y, p, e, a, tr in ex.map(_worker_polar, tasks, chunksize=40):
                res_p[idx] = tp; labels[idx] = y; part[idx] = p; env[idx] = e; act[idx] = a; trial[idx] = tr
        X_p = np.stack(res_p).astype(np.float32)
        assert np.isfinite(X_p).all(), "Non-finite values in X_p!"
        np.savez_compressed(POLAR_RESAMPLED_CACHE, X=X_p, y=labels, participant=part, environment=env, activity=act, trial=trial)
        print(f"[cache] Saved {POLAR_RESAMPLED_CACHE} ({X_p.shape}) in {time.time() - t0:.1f}s")
        return

    print(f"[cache] Building audited 11ch + resampled 8ch caches for {len(samples)} trials ...", flush=True)

    tasks = list(enumerate(samples))
    res_11 = [None] * len(samples)
    res_8r = [None] * len(samples)
    labels = np.zeros(len(samples), dtype=np.int64)
    part = np.zeros(len(samples), dtype=np.int32)
    env = np.zeros(len(samples), dtype=np.int32)
    act = np.zeros(len(samples), dtype=np.int32)
    trial = np.zeros(len(samples), dtype=np.int32)

    with ProcessPoolExecutor(max_workers=8) as ex:
        for idx, t11, t8r, y, p, e, a, tr in ex.map(_worker, tasks, chunksize=40):
            res_11[idx] = t11
            res_8r[idx] = t8r
            labels[idx] = y
            part[idx] = p
            env[idx] = e
            act[idx] = a
            trial[idx] = tr

    X_11 = np.stack(res_11).astype(np.float32)
    X_8r = np.stack(res_8r).astype(np.float32)

    assert np.isfinite(X_11).all(), "Non-finite values in X_11!"
    assert np.isfinite(X_8r).all(), "Non-finite values in X_8r!"

    np.savez_compressed(MAIN_CACHE, X=X_11, y=labels, participant=part, environment=env, activity=act, trial=trial)
    np.savez_compressed(RESAMPLED_CACHE, X=X_8r, y=labels, participant=part, environment=env, activity=act, trial=trial)
    print(f"[cache] Saved {MAIN_CACHE} ({X_11.shape}) & {RESAMPLED_CACHE} ({X_8r.shape}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
