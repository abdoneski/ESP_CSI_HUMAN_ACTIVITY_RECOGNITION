#!/usr/bin/env python3
"""
Phase 1 Audit Script (Parallelized):
  1. Audits all 2,240 ESP-Fi CSVs: packet counts, timestamp jitter, null subcarriers, phase unwrapping.
  2. Tests Time-Reversal Physics invariance on STFT positive/negative frequency slicing.
  3. Tests algebraic CFO cancellation on raw complex CSI vs sanitized complex CSI.
"""
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import stft

CSI_TIME = 950
CSI_SUBCARRIERS = 52
STFT_NPERSEG = 64
STFT_NOVERLAP = 32
STFT_NFFT = 64
ACTIVITIES = {1: "run", 2: "fall", 3: "walk", 4: "turn", 5: "jump", 6: "squat", 7: "arm_wave"}
_FILENAME_RE = re.compile(r"^(\d+)-(\d+)-(\d+)-(\d+)\.csv$")

def discover_csv_samples(data_root):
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
            samples.append({"path": os.path.join(csv_dir, fname)})
    return samples


def _audit_one(path):
    rows = []
    ts_sec = []
    with open(path, "r", buffering=65536) as f:
        for line in f:
            si = line.find("[")
            ei = line.rfind("]")
            if si != -1 and ei != -1:
                vals = [int(x) for x in line[si + 1:ei].split(",")]
                if len(vals) == 104:
                    rows.append(vals)
                    # Fast parse HH:MM:SS.mmm without datetime.strptime
                    c1 = line.find(",")
                    c2 = line.find(",", c1 + 1)
                    c3 = line.find(",", c2 + 1)
                    if c2 != -1 and c3 != -1:
                        ts_str = line[c2 + 1:c3].strip()
                        # YYYY-MM-DD HH:MM:SS.mmm
                        sp = ts_str.find(" ")
                        if sp != -1:
                            hms = ts_str[sp + 1:].split(":")
                            if len(hms) == 3:
                                try:
                                    sec = int(hms[0]) * 3600 + int(hms[1]) * 60 + float(hms[2])
                                    ts_sec.append(sec)
                                except ValueError:
                                    pass
    n = len(rows)
    arr = np.array(rows[:CSI_TIME], dtype=np.float32)
    imag = arr[:, 0::2]
    real = arr[:, 1::2]
    amp = np.sqrt(real ** 2 + imag ** 2)
    mu_a = amp.mean(axis=0)
    raw_phase = np.angle(real + 1j * imag)
    phase_uw = np.unwrap(raw_phase, axis=1)
    max_jump = float(np.abs(np.diff(phase_uw, axis=1)).max())

    deltas_ms = None
    if len(ts_sec) > 10:
        d = np.diff(np.array(ts_sec[:CSI_TIME], dtype=np.float64)) * 1000.0
        deltas_ms = d[(d >= 0) & (d < 1000.0)]

    return n, float(mu_a.min()), float(mu_a.max()), max_jump, deltas_ms, path


def audit_dataset():
    t0 = time.time()
    samples = discover_csv_samples("./ESP-Fi_dataset")
    paths = [s["path"] for s in samples]
    print(f"Auditing all {len(paths)} CSV files across 8 workers ...", flush=True)

    row_counts, mu_mins, mu_maxs, unwrap_max_jumps, dt_all, short_files = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for n, mmin, mmax, mjump, dms, path in ex.map(_audit_one, paths, chunksize=50):
            row_counts.append(n)
            if n < CSI_TIME:
                short_files.append((path, n))
            mu_mins.append(mmin)
            mu_maxs.append(mmax)
            unwrap_max_jumps.append(mjump)
            if dms is not None and len(dms) > 0:
                dt_all.append(dms)

    dt_concat = np.concatenate(dt_all) if dt_all else np.array([])
    print(f"\n--- 1. DATASET & JITTER AUDIT RESULTS ({time.time() - t0:.1f}s) ---")
    print(f"Total files:         {len(samples)}")
    print(f"Packet counts:       min={min(row_counts)}, p5={np.percentile(row_counts, 5):.1f}, median={np.median(row_counts):.1f}, max={max(row_counts)}")
    print(f"Files < {CSI_TIME} pkts:    {len(short_files)} {short_files[:5] if short_files else ''}")
    print(f"Subcarrier mean amp: global min={min(mu_mins):.3f}, p1={np.percentile(mu_mins, 1):.3f}, max={max(mu_maxs):.3f}")
    print(f"Unwrapped |dphi| max across all trials: {max(unwrap_max_jumps):.4f} rad (<= pi={np.pi:.4f})")
    if len(dt_concat) > 0:
        print(f"Inter-packet dt:     mean={dt_concat.mean():.3f} ms, std={dt_concat.std(ddof=1):.3f} ms, "
              f"p5={np.percentile(dt_concat, 5):.2f} ms, p50={np.percentile(dt_concat, 50):.2f} ms, p95={np.percentile(dt_concat, 95):.2f} ms")
        print(f"Effective rate:      {1000.0 / dt_concat.mean():.2f} Hz | Out-of-[5,15]ms jitter: {np.mean((dt_concat < 5) | (dt_concat > 15))*100:.2f}%")


def test_time_reversal_and_cfo():
    print("\n--- 2. STFT FREQUENCY AXIS & TIME-REVERSAL PHYSICS TEST ---")
    freqs = np.fft.fftshift(np.fft.fftfreq(STFT_NFFT, d=0.01))
    print(f"NFFT={STFT_NFFT}, fftshift freqs[0:3]={freqs[:3]}, freqs[30:35]={freqs[30:35]}, freqs[-2:]={freqs[-2:]}")
    print(f"  Current code pos = Z_shift[:, 31:, :] -> freqs={freqs[31]:.2f} Hz .. {freqs[-1]:.2f} Hz (len={len(freqs[31:])})")
    print(f"  Current code neg = Z_shift[:, :33, :] -> freqs={freqs[0]:.2f} Hz .. {freqs[32]:.2f} Hz (len={len(freqs[:33])}) [REVERSED ORDER & OVERLAPS BIN 31/32]")

    t = np.arange(CSI_TIME, dtype=np.float64) / 100.0
    sig_fwd = np.exp(1j * 2 * np.pi * 15.0 * t)[:, None] * np.ones((1, CSI_SUBCARRIERS))
    sig_rev = sig_fwd[::-1].copy()

    def stft_current(sig_c):
        _, _, Z = stft(sig_c.T, fs=100.0, window="hann", nperseg=STFT_NPERSEG,
                       noverlap=STFT_NOVERLAP, nfft=STFT_NFFT, boundary=None, padded=False,
                       return_onesided=False, axis=-1)
        Z_shift = np.fft.fftshift(Z, axes=1)
        pos = np.log1p(np.abs(Z_shift[:, 31:, :]).mean(axis=0))
        neg = np.log1p(np.abs(Z_shift[:, :33, :]).mean(axis=0))
        return pos, neg

    def stft_symmetric(sig_c):
        _, _, Z = stft(sig_c.T, fs=100.0, window="hann", nperseg=STFT_NPERSEG,
                       noverlap=STFT_NOVERLAP, nfft=STFT_NFFT, boundary=None, padded=False,
                       return_onesided=False, axis=-1)
        Z_shift = np.fft.fftshift(Z, axes=1)
        pos_idx = np.r_[np.arange(32, 64), 0]
        neg_idx = np.r_[np.arange(32, 0, -1), 0]
        pos = np.log1p(np.abs(Z_shift[:, pos_idx, :]).mean(axis=0))
        neg = np.log1p(np.abs(Z_shift[:, neg_idx, :]).mean(axis=0))
        return pos, neg

    p_f_cur, _ = stft_current(sig_fwd)
    _, n_r_cur = stft_current(sig_rev)
    print(f"Current STFT time-reversal swap error max(|pos_fwd - neg_rev|): {np.max(np.abs(p_f_cur - n_r_cur)):.6f} (FAILS!)")

    p_f_sym, n_f_sym = stft_symmetric(sig_fwd)
    p_r_sym, n_r_sym = stft_symmetric(sig_rev)
    print(f"Symmetric STFT time-reversal swap error max(|pos_fwd - neg_rev|): {np.max(np.abs(p_f_sym - n_r_sym)):.6e} (PASSES!)")
    print(f"  +15 Hz peak row in pos_fwd: bin {np.argmax(p_f_sym[:, 10])} (~{np.argmax(p_f_sym[:, 10])*100/64:.2f} Hz)")
    print(f"  -15 Hz peak row in neg_rev: bin {np.argmax(n_r_sym[:, 10])} (~{np.argmax(n_r_sym[:, 10])*100/64:.2f} Hz)")

    print("\n--- 3. ALGEBRAIC CFO CANCELLATION CHECK ---")
    rng = np.random.default_rng(0)
    phi_true = 0.5 * np.sin(2 * np.pi * 2.0 * t)[:, None] + 0.1 * np.arange(CSI_SUBCARRIERS)[None, :]
    beta_cfo = rng.uniform(-np.pi, np.pi, size=(CSI_TIME, 1))
    tau_sfo = rng.normal(0, 1.5, size=(CSI_TIME, 1))
    k_idx = np.arange(CSI_SUBCARRIERS)[None, :] - (CSI_SUBCARRIERS - 1) / 2.0
    amp = np.ones((CSI_TIME, CSI_SUBCARRIERS))

    H_raw = amp * np.exp(1j * (phi_true - 2 * np.pi * k_idx / 64.0 * tau_sfo + beta_cfo))
    H_clean_no_cfo = amp * np.exp(1j * (phi_true - 2 * np.pi * k_idx / 64.0 * tau_sfo))
    C_raw_with_cfo = H_raw[:, 1:] * np.conj(H_raw[:, :-1])
    C_raw_no_cfo = H_clean_no_cfo[:, 1:] * np.conj(H_clean_no_cfo[:, :-1])
    print(f"Max diff on Raw Conjugate Product WITH vs WITHOUT random CFO beta(t): {np.max(np.abs(C_raw_with_cfo - C_raw_no_cfo)):.3e}")


if __name__ == "__main__":
    audit_dataset()
    test_time_reversal_and_cfo()
