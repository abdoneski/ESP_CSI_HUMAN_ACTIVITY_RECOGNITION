"""
ESP-Fi HAR — MULTIMODAL (Amplitude + Sanitized Phase + Doppler Effect) Model Training.

Trained on:
  1. Amplitude STFT (Energy & Envelope Dynamics)
  2. Amplitude First-Difference STFT (Sudden Acceleration / Energy Change)
  3. Amplitude Wavelet DWT STFT (Multi-scale Detail)
  4. Sanitized Phase STFT (Linear Unwrapped Subcarrier Phase Calibration)
  5. Phase Velocity STFT (Temporal Phase Rate of Change)
  6. Positive Doppler STFT (Forward / Approach Micro-Doppler Spectrum)
  7. Negative Doppler STFT (Backward / Recede Micro-Doppler Spectrum)
  8. Subcarrier Conjugate Product STFT (CFO-free Differential Doppler Spectrum)

Architecture:
  - Input Channel Attention (SE-Block) for adaptive physical modality weighting
  - 2D Residual Convolutional Backbone with frequency downsampling
  - Bidirectional GRU to capture temporal progression across action timeline
  - Temporal Attention Pooling to focus on critical motion instants
  - SpecAugment (Time & Frequency Masking) + Label Smoothing regularization
"""

import os
import sys
import re
import time
import random
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy.signal as signal
from scipy.signal import stft
import pywt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_ROOT = "./ESP-Fi_dataset"
CACHE_DIR = "./cache"
CACHE_FILE = os.path.join(CACHE_DIR, "espfi_multimodal_physical_cache.npz")
OUTPUT_DIR = "./model_out/multimodal_physical"

SEED = 666
BATCH_SIZE = 32
MAX_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
EARLY_STOPPING_PATIENCE = 12
LR_PATIENCE = 5
LR_FACTOR = 0.5
VALIDATION_RATIO = 0.10
LABEL_SMOOTHING = 0.08

CSI_TIME = 950
CSI_SUBCARRIERS = 52
STFT_NPERSEG = 64
STFT_NOVERLAP = 32
STFT_NFFT = 64
STFT_FREQ_BINS = STFT_NFFT // 2 + 1  # 33
STFT_TIME_FRAMES = 1 + (CSI_TIME - STFT_NPERSEG) // (STFT_NPERSEG - STFT_NOVERLAP)  # 28
NUM_CHANNELS = 8

ACTIVITIES = {
    1: "run",
    2: "fall",
    3: "walk",
    4: "turn",
    5: "jump",
    6: "squat",
    7: "arm_wave"
}
CLASS_NAMES = list(ACTIVITIES.values())
NUM_CLASSES = len(CLASS_NAMES)


def log(*a, **kw):
    print(*a, **kw, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATA EXTRACTION & PREPROCESSING (AMP + PHASE + DOPPLER)
# ============================================================

_FILENAME_RE = re.compile(r"^(\d+)-(\d+)-(\d+)-(\d+)\.csv$")


def extract_sample_8ch(csv_path):
    """
    Parse raw ESP32 CSI CSV (104 signed integers per packet = 52 pairs of imag, real).
    Extract 8 physical channels of (33, 28) STFT representations:
      0: Normalized Amplitude
      1: Amplitude First-Difference
      2: Amplitude Wavelet DWT Level-3 Approximation (db4 cA3)
      3: Sanitized Unwrapped Phase
      4: Phase Velocity (Temporal Derivative)
      5: Forward / Positive Micro-Doppler Spectrum
      6: Backward / Negative Micro-Doppler Spectrum
      7: Subcarrier Conjugate Product Cross-Doppler Spectrum
    """
    rows = []
    with open(csv_path, "r", buffering=65536) as f:
        for line in f:
            si = line.find("[")
            ei = line.rfind("]")
            if si != -1 and ei != -1:
                vals = [int(x) for x in line[si + 1:ei].split(",")]
                if len(vals) == 104:
                    rows.append(vals)
                    if len(rows) == CSI_TIME:
                        break

    raw = np.array(rows, dtype=np.float32)
    if len(raw) < CSI_TIME:
        pad = np.zeros((CSI_TIME - len(raw), 104), dtype=np.float32)
        raw = np.vstack([raw, pad]) if len(raw) > 0 else np.zeros((CSI_TIME, 104), dtype=np.float32)

    # In ESP32 CSI: pairs are (imag, real)
    imag = raw[:, 0::2]
    real = raw[:, 1::2]

    # --- 1. Amplitude ---
    amp = np.sqrt(real ** 2 + imag ** 2)
    mu_a = amp.mean(axis=0, keepdims=True)
    sd_a = amp.std(axis=0, keepdims=True) + 1e-8
    amp_norm = (amp - mu_a) / sd_a
    amp_diff = np.diff(amp_norm, axis=0, prepend=amp_norm[0:1])

    # Wavelet DWT Level-3 approximation (db4 cA3)
    coeffs = pywt.wavedec(amp_norm, "db4", level=3, axis=0)
    dwt_iso = [coeffs[0], np.zeros_like(coeffs[1]), np.zeros_like(coeffs[2]), np.zeros_like(coeffs[3])]
    amp_dwt_cA3 = pywt.waverec(dwt_iso, "db4", axis=0)[:CSI_TIME]

    # --- 2. Phase Sanitization ---
    raw_phase = np.angle(real + 1j * imag)
    # Unwrap across subcarriers
    phase_unwrapped = np.unwrap(raw_phase, axis=1)
    k = np.arange(CSI_SUBCARRIERS, dtype=np.float32) - (CSI_SUBCARRIERS - 1) / 2.0
    denom = np.sum(k ** 2)
    slope = np.sum(k * (phase_unwrapped - phase_unwrapped.mean(axis=1, keepdims=True)),
                   axis=1, keepdims=True) / denom
    phase_san = phase_unwrapped - (slope * k + phase_unwrapped.mean(axis=1, keepdims=True))
    phase_diff = np.diff(phase_san, axis=0, prepend=phase_san[0:1])

    # --- 3. Doppler Effect (Micro-Doppler Signed Spectrum) ---
    # Guarded strictly positive amplitude scaling (mean=1.0 per active subcarrier)
    amp_physical = amp / np.maximum(mu_a, 1e-3)
    complex_san = amp_physical * np.exp(1j * phase_san)
    complex_dyn = complex_san - complex_san.mean(axis=0, keepdims=True)

    # Subcarrier conjugate cross product on RAW complex CSI BEFORE sanitization:
    # C_raw(t, k) = H_raw(t, k) * conj(H_raw(t, k-1)) algebraically cancels common-mode CFO & beta(t).
    complex_raw = amp_physical * np.exp(1j * raw_phase)
    conj_raw = complex_raw[:, 1:] * np.conj(complex_raw[:, :-1])
    conj_dyn = conj_raw - conj_raw.mean(axis=0, keepdims=True)

    # --- STFT Helper Functions ---
    def get_stft_real(sig):
        _, _, Z = stft(sig.T, fs=100.0, window="hann", nperseg=STFT_NPERSEG,
                       noverlap=STFT_NOVERLAP, nfft=STFT_NFFT,
                       boundary=None, padded=False, return_onesided=True, axis=-1)
        m = np.log1p(np.abs(Z).mean(axis=0))
        return ((m - m.mean()) / (m.std() + 1e-8)).astype(np.float32)

    def get_stft_complex(sig_complex):
        _, _, Z = stft(sig_complex.T, fs=100.0, window="hann", nperseg=STFT_NPERSEG,
                       noverlap=STFT_NOVERLAP, nfft=STFT_NFFT,
                       boundary=None, padded=False, return_onesided=False, axis=-1)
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

    ch_amp = get_stft_real(amp_norm)
    ch_amp_diff = get_stft_real(amp_diff)
    ch_amp_dwt = get_stft_real(amp_dwt_cA3)
    ch_phase_san = get_stft_real(phase_san)
    ch_phase_diff = get_stft_real(phase_diff)
    ch_dop_pos, ch_dop_neg, _ = get_stft_complex(complex_dyn)
    _, _, ch_conj_dop = get_stft_complex(conj_dyn)

    tensor = np.stack([
        ch_amp, ch_amp_diff, ch_amp_dwt,
        ch_phase_san, ch_phase_diff,
        ch_dop_pos, ch_dop_neg, ch_conj_dop
    ], axis=0).astype(np.float32)

    return tensor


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
            samples.append({
                "path": os.path.join(csv_dir, fname),
                "label": activity - 1,
                "environment": env,
                "participant": participant,
                "activity": activity,
                "trial": trial,
            })
    return samples


def worker_extract(item):
    idx, sample = item
    tensor = extract_sample_8ch(sample["path"])
    return idx, tensor, sample["label"], sample["participant"], sample["environment"], sample["activity"]


def get_or_create_cache(samples):
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(CACHE_FILE):
        log(f"[cache] Loading precomputed multimodal features from {CACHE_FILE} ...")
        t0 = time.time()
        data = np.load(CACHE_FILE)
        X = data["X"]
        y = data["y"]
        meta = {
            "participant": data["participant"],
            "environment": data["environment"],
            "activity": data["activity"]
        }
        log(f"[cache] Loaded {len(X)} samples in {time.time() - t0:.2f}s | Shape: {X.shape}")
        return X, y, meta

    log(f"[cache] Extracting Amplitude, Phase, and Doppler features for {len(samples)} samples ...")
    t0 = time.time()
    n_workers = min(os.cpu_count() or 4, 8)
    log(f"[cache] Spawning ProcessPoolExecutor with {n_workers} worker processes ...")

    tasks = list(enumerate(samples))
    results = [None] * len(samples)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(worker_extract, task): task[0] for task in tasks}
        completed = 0
        for f in as_completed(futures):
            idx, tensor, label, part, env, act = f.result()
            results[idx] = (tensor, label, part, env, act)
            completed += 1
            if completed % 200 == 0 or completed == len(samples):
                log(f"        Processed {completed}/{len(samples)} samples ({time.time() - t0:.1f}s)")

    X = np.stack([r[0] for r in results]).astype(np.float32)
    y = np.array([r[1] for r in results], dtype=np.int64)
    participant = np.array([r[2] for r in results], dtype=np.int32)
    environment = np.array([r[3] for r in results], dtype=np.int32)
    activity = np.array([r[4] for r in results], dtype=np.int32)

    log(f"[cache] Saving features to {CACHE_FILE} (size: {X.nbytes / 1e6:.1f} MB) ...")
    np.savez_compressed(
        CACHE_FILE,
        X=X,
        y=y,
        participant=participant,
        environment=environment,
        activity=activity
    )
    log(f"[cache] Extraction complete in {time.time() - t0:.1f}s!")
    meta = {"participant": participant, "environment": environment, "activity": activity}
    return X, y, meta


# ============================================================
# DATASET & ON-THE-FLY SPECAUGMENT
# ============================================================

class MultimodalCSIDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = X
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        y = self.y[idx]

        if self.augment:
            # SpecAugment: Frequency Masking
            if random.random() < 0.5:
                f_start = random.randint(0, STFT_FREQ_BINS - 5)
                f_width = random.randint(1, 4)
                x[:, f_start:f_start + f_width, :] = 0.0

            # SpecAugment: Time Masking
            if random.random() < 0.5:
                t_start = random.randint(0, STFT_TIME_FRAMES - 4)
                t_width = random.randint(1, 3)
                x[:, :, t_start:t_start + t_width] = 0.0

            # Channel Dropout (randomly mute 1 channel to enforce cross-modal robustness)
            if random.random() < 0.2 and x.shape[0] > 1:
                drop_ch = random.randint(0, x.shape[0] - 1)
                x[drop_ch, :, :] = 0.0

            # Subtle Gaussian noise
            if random.random() < 0.4:
                x += np.random.normal(0, 0.02, x.shape).astype(np.float32)

        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


# ============================================================
# MODEL: MULTIMODAL RESNET-SE-ATTENTION NETWORK
# ============================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for adaptive feature weighting."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU6(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * weight


class ResConvBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=(1, 1)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
            SEBlock(out_c)
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_c)
        ) if in_c != out_c or stride != (1, 1) else nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


class CSIMultimodalNet(nn.Module):
    """
    Multimodal Network for WiFi CSI HAR:
      1. Physical Modality Attention (SE-Block on 8 channels)
      2. Residual Multi-scale Spectral Feature Extractor
      3. Frequency-to-Time sequence projection
      4. Bidirectional GRU for action sequence modeling
      5. Temporal Attention Pooling across action progression
      6. Regularized Classification Head
    """
    def __init__(self, in_channels=8, num_classes=7):
        super().__init__()
        # Dynamic weighting of Amplitude, Phase, and Doppler channels
        self.input_channel_se = SEBlock(in_channels, reduction=2)

        # Spatial/Frequency Convolutional Backbone
        self.stage1 = ResConvBlock(in_channels, 24, stride=(1, 1))
        self.stage2 = ResConvBlock(24, 48, stride=(2, 1))  # freq 33 -> 17, keep time 28
        self.stage3 = ResConvBlock(48, 72, stride=(2, 1))  # freq 17 -> 9, keep time 28

        # Pool across frequency axis, preserving exact temporal evolution
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))

        # Temporal sequence modeling
        self.gru = nn.GRU(72, 36, num_layers=1, batch_first=True, bidirectional=True)

        # Temporal Attention Mechanism
        self.temporal_attn = nn.Sequential(
            nn.Linear(72, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.LayerNorm(72),
            nn.Linear(72, 64),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: (B, 8, 33, 28)
        x = self.input_channel_se(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        # Squeeze frequency dimension: (B, 72, 1, 28) -> (B, 28, 72)
        seq = self.freq_pool(x).squeeze(2).permute(0, 2, 1)

        # Temporal GRU sequence modeling
        gru_out, _ = self.gru(seq)  # (B, 28, 72)

        # Attention weights over time frames
        attn_scores = self.temporal_attn(gru_out)  # (B, 28, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context = torch.sum(gru_out * attn_weights, dim=1)  # (B, 72)

        out = self.classifier(context)
        return out


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n_samples = 0.0, 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            total_loss += loss.item() * xb.size(0)
            n_samples += xb.size(0)
            preds = out.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(yb.cpu().numpy())

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    avg_loss = total_loss / max(n_samples, 1)
    return avg_loss, acc, f1, y_true, y_pred


# ============================================================
# TRAINING PIPELINE
# ============================================================

def main():
    log("=" * 65)
    log("ESP-Fi HAR — MULTIMODAL MODEL (Amplitude + Phase + Doppler)")
    log("=" * 65)
    log(f"[cfg] Max Epochs={MAX_EPOCHS} | Batch Size={BATCH_SIZE} | LR={LEARNING_RATE}")
    log(f"[cfg] Label Smoothing={LABEL_SMOOTHING} | Weight Decay={WEIGHT_DECAY}")
    log(f"[cfg] Modalities: 8 Channels [Amp, AmpDiff, AmpDWT, PhaseSan, PhaseDiff, DopPos, DopNeg, DopConj]")

    set_seed(SEED)

    # 1. Discover CSV samples
    samples = discover_csv_samples(DATA_ROOT)
    log(f"[data] Discovered {len(samples)} valid CSV samples across 4 environments and 8 participants")

    # 2. Get or precompute cache
    X, y, meta = get_or_create_cache(samples)

    # 3. Stratified Train / Validation Split (Identical 90/10 split protocol)
    indices = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        indices, test_size=VALIDATION_RATIO, random_state=SEED, stratify=y
    )
    log(f"[split] Train count: {len(train_idx)} | Validation count: {len(val_idx)}")

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    train_ds = MultimodalCSIDataset(X_train, y_train, augment=True)
    val_ds = MultimodalCSIDataset(X_val, y_val, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[device] Training on {device}")

    model = CSIMultimodalNet(in_channels=NUM_CHANNELS, num_classes=NUM_CLASSES).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[model] Architecture parameters: {param_count:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    best_ckpt_path = os.path.join(OUTPUT_DIR, "best_multimodal_model.pth")

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    log("-" * 65)
    log("Starting Multimodal Training...")
    log("-" * 65)

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        running_loss, total_seen, correct = 0.0, 0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            total_seen += xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()

        scheduler.step()
        tr_loss = running_loss / total_seen
        tr_acc = correct / total_seen

        va_loss, va_acc, va_f1, _, _ = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        log(f"[Epoch {epoch:02d}/{MAX_EPOCHS:02d}] "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f} F1: {va_f1:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e} ({elapsed:.1f}s)")

        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_val_acc = va_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            log(f"             ===> New Best Val F1: {best_val_f1:.4f} (Acc: {best_val_acc:.4f})")
        else:
            no_improve += 1
            if no_improve >= EARLY_STOPPING_PATIENCE:
                log(f"[stop] Early stopping triggered after {EARLY_STOPPING_PATIENCE} epochs without improvement.")
                break

    # Final evaluation with best weights
    model.load_state_dict(best_state)
    va_loss, va_acc, va_f1, y_true, y_pred = evaluate(model, val_loader, criterion, device)

    log("=" * 65)
    log(f"[BEST RESULT] Epoch {best_epoch} | Best Val F1: {best_val_f1:.4f} | Best Val Accuracy: {best_val_acc:.4f}")
    log("=" * 65)
    log("\nFinal Validation Classification Report:")
    report_str = classification_report(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    log(report_str)

    log("Confusion Matrix (rows=actual, cols=predicted):")
    cm_str = str(confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES))))
    log(cm_str)

    # Save best model checkpoint
    checkpoint = {
        "model_state_dict": best_state,
        "epoch": best_epoch,
        "validation_f1": float(best_val_f1),
        "validation_accuracy": float(best_val_acc),
        "input_shape": (NUM_CHANNELS, STFT_FREQ_BINS, STFT_TIME_FRAMES),
        "channels": [
            "amp_stft", "amp_diff_stft", "amp_dwt_stft",
            "phase_san_stft", "phase_diff_stft",
            "dop_pos_stft", "dop_neg_stft", "dop_conj_stft"
        ],
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }
    torch.save(checkpoint, best_ckpt_path)
    log(f"[save] Model saved to: {os.path.abspath(best_ckpt_path)}")

    # Save summary report
    summary_path = os.path.join(OUTPUT_DIR, "training_summary.txt")
    with open(summary_path, "w") as f:
        f.write("ESP-Fi HAR — MULTIMODAL MODEL (Amp + Phase + Doppler)\n")
        f.write("=" * 65 + "\n")
        f.write(f"Channels: {checkpoint['channels']}\n")
        f.write(f"Train samples: {len(train_idx)}\n")
        f.write(f"Val samples:   {len(val_idx)}\n")
        f.write(f"Best epoch:    {best_epoch}\n")
        f.write(f"Best val acc:  {best_val_acc:.4f}\n")
        f.write(f"Best val f1:   {best_val_f1:.4f}\n\n")
        f.write(report_str + "\n\n")
        f.write(cm_str + "\n")
    log(f"[save] Training summary saved to: {os.path.abspath(summary_path)}")


if __name__ == "__main__":
    main()
