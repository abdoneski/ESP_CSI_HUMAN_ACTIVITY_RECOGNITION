"""
ESP-Fi HAR — FINAL model training for deployment.

- Trains on ALL participants (no held-out participant).
- Validation: stratified 10% split by (class), drawn from the combined pool.
- Same preprocessing, augmentation, model, and shape as before.
- Produces ONE checkpoint, drop-in for inference_ensemble.py's fast path.

Report the LOSO number (74.6% ± 4.8%) separately as the honest
generalization estimate; this script produces the artifact you ship.
"""
import os
import sys
import re
import random
import time

import numpy as np
import scipy.io as sio
from scipy.signal import stft, savgol_filter
import pywt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report
)


# ============================================================
# CONFIG
# ============================================================

DATA_ROOT = "./ESP-Fi_dataset"
OUTPUT_DIR = "./model_out/final"

SG_ENABLED = True
SG_WINDOW = 51
SG_POLYORDER = 2

USE_PCA = False
PCA_K = 10

SEED = 666
BATCH_SIZE = 32
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 10
LR_PATIENCE = 5
LR_FACTOR = 0.5
N_AUGMENTED_COPIES = 1

CLASS_AUG_MULTIPLIER = {
    "run": 1, "fall": 1, "walk": 3, "turn": 3,
    "jump": 3, "squat": 1, "arm_wave": 1,
}

VALIDATION_RATIO = 0.10          # stratified from full pool
RUN_FINAL_EVAL_ON_VAL = True     # prints val classification report at end

# --- locked ---
CSI_KEY = "CSIamp"
CSI_TIME = 950
CSI_SUBCARRIERS = 52
DWT_WAVELET = "db4"
DWT_LEVEL = 3
STFT_NPERSEG = 64
STFT_NOVERLAP = 32
STFT_NFFT = 64
STFT_FREQ_BINS = STFT_NFFT // 2 + 1
STFT_TIME_FRAMES = 1 + (CSI_TIME - STFT_NPERSEG) // (STFT_NPERSEG - STFT_NOVERLAP)
CSI_CHANNELS = 6

ACTIVITIES = {1: "run", 2: "fall", 3: "walk", 4: "turn",
              5: "jump", 6: "squat", 7: "arm_wave"}
CLASS_NAMES = list(ACTIVITIES.values())
NUM_CLASSES = len(CLASS_NAMES)

SAMPLING_WEIGHTS = {
    "run": 1.0, "fall": 1.0, "walk": 1.5, "turn": 2.0,
    "jump": 1.5, "squat": 1.5, "arm_wave": 1.5
}


# ============================================================
# UTIL
# ============================================================

def log(*a, **kw):
    print(*a, **kw, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# DATA DISCOVERY
# ============================================================

_FILENAME_RE = re.compile(r"^(\d+)-(\d+)-(\d+)-(\d+)\.mat$")
_ENV_FOLDER_RE = re.compile(r"EnvironmentNo\.(\d+)", re.IGNORECASE)


def find_samples(data_root):
    if not os.path.isdir(data_root):
        log(f"[FATAL] not a directory: {os.path.abspath(data_root)}")
        sys.exit(1)
    samples = []
    for env_dir in sorted(os.listdir(data_root)):
        env_path = os.path.join(data_root, env_dir)
        if not os.path.isdir(env_path):
            continue
        m_env = _ENV_FOLDER_RE.search(env_dir)
        folder_env = int(m_env.group(1)) if m_env else None
        mat_dir = None
        for root, _, files in os.walk(env_path):
            if any(f.endswith(".mat") for f in files):
                mat_dir = root
                break
        if mat_dir is None:
            continue
        n_before = len(samples)
        for fname in sorted(os.listdir(mat_dir)):
            if not fname.endswith(".mat"):
                continue
            fm = _FILENAME_RE.match(fname)
            if fm is None:
                continue
            file_env = int(fm.group(1))
            participant = int(fm.group(2))
            activity = int(fm.group(3))
            trial = int(fm.group(4))
            env = file_env if file_env in (1, 2, 3, 4) else folder_env
            if env not in (1, 2, 3, 4) or activity not in ACTIVITIES:
                continue
            samples.append({
                "path": os.path.join(mat_dir, fname),
                "label": activity - 1,
                "environment": env,
                "participant": participant,
                "activity": activity,
                "trial": trial,
            })
        log(f"[scan] {env_dir}: +{len(samples) - n_before}")
    if not samples:
        log("[FATAL] no valid files")
        sys.exit(1)
    log(f"[scan] total={len(samples)}  "
        f"participants={sorted({s['participant'] for s in samples})}")
    return samples


# ============================================================
# PREPROCESSING
# ============================================================

def load_csi(path):
    mat = sio.loadmat(path)
    x = mat[CSI_KEY]
    if x.shape == (CSI_SUBCARRIERS, CSI_TIME):
        x = x.T
    elif x.shape != (CSI_TIME, CSI_SUBCARRIERS):
        raise ValueError(f"bad shape {x.shape} in {path}")
    x = x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"NaN in {path}")
    return x


def savgol_csi(x, w, p):
    if x.shape[0] <= w:
        return x
    return savgol_filter(x, window_length=w, polyorder=p,
                         axis=0, mode="interp").astype(np.float32)


def fit_pca(csi_list, k):
    X = np.concatenate(csi_list, axis=0).astype(np.float64)
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1][:k]
    return mean.astype(np.float32), eigvecs[:, idx].T.astype(np.float32)


def pca_denoise(x, mean, comps):
    return (x - mean) @ comps.T @ comps + mean


def normalize_subcarriers(x):
    m = x.mean(axis=0, keepdims=True)
    s = x.std(axis=0, keepdims=True)
    return ((x - m) / (s + 1e-8)).astype(np.float32)


def dwt_components(amp):
    out = np.zeros((4, CSI_TIME, CSI_SUBCARRIERS), dtype=np.float32)
    for sc in range(CSI_SUBCARRIERS):
        coeffs = pywt.wavedec(amp[:, sc], wavelet=DWT_WAVELET, level=DWT_LEVEL)
        for ci in range(4):
            iso = [c if i == ci else np.zeros_like(c) for i, c in enumerate(coeffs)]
            rec = pywt.waverec(iso, wavelet=DWT_WAVELET)[:CSI_TIME]
            out[ci, :, sc] = rec
    return out


def stft_map(sig):
    acc = []
    for sc in range(CSI_SUBCARRIERS):
        _, _, Z = stft(sig[:, sc], fs=1.0, window="hann",
                       nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP,
                       nfft=STFT_NFFT, boundary=None, padded=False,
                       return_onesided=True)
        acc.append(np.abs(Z))
    rep = np.mean(np.asarray(acc, dtype=np.float32), axis=0)
    rep = np.log1p(rep)
    return ((rep - rep.mean()) / (rep.std() + 1e-8)).astype(np.float32)


def create_representation(x):
    amp = normalize_subcarriers(x)
    diff = np.diff(amp, axis=0, prepend=amp[0:1]).astype(np.float32)
    dwt = dwt_components(amp)
    rep = np.stack([
        stft_map(amp), stft_map(diff),
        stft_map(dwt[0]), stft_map(dwt[1]),
        stft_map(dwt[2]), stft_map(dwt[3]),
    ], axis=0).astype(np.float32)
    if rep.shape != (CSI_CHANNELS, STFT_FREQ_BINS, STFT_TIME_FRAMES):
        raise RuntimeError(f"bad rep {rep.shape}")
    return rep


def augment_raw(x):
    x = x.copy()
    if random.random() < 0.50:
        x *= np.random.uniform(0.97, 1.03)
    if random.random() < 0.50:
        x += np.random.normal(0, np.random.uniform(0.005, 0.015), x.shape).astype(np.float32)
    if random.random() < 0.40:
        sh = random.randint(-10, 10)
        if sh > 0:
            x[sh:] = x[:-sh]; x[:sh] = x[sh:sh + 1]
        elif sh < 0:
            s = -sh; x[:-s] = x[s:]; x[-s:] = x[-s - 1:-s]
    if random.random() < 0.20:
        ml = random.randint(5, 15)
        st = random.randint(0, CSI_TIME - ml)
        x[st:st + ml] = 0.0
    return x.astype(np.float32)


# ============================================================
# BUILD
# ============================================================

def build_tensors(samples, pca_mean, pca_comps, augment, tag=""):
    X, y = [], []
    t0 = time.time()
    for i, s in enumerate(samples):
        x = load_csi(s["path"])
        if SG_ENABLED:
            x = savgol_csi(x, SG_WINDOW, SG_POLYORDER)
        if USE_PCA and pca_mean is not None:
            x = pca_denoise(x, pca_mean, pca_comps)

        if augment:
            mult = CLASS_AUG_MULTIPLIER.get(ACTIVITIES[s["activity"]], 1)
            for _ in range(N_AUGMENTED_COPIES * mult):
                X.append(create_representation(augment_raw(x)))
                y.append(s["label"])
        else:
            X.append(create_representation(x))
            y.append(s["label"])

        if (i + 1) % 200 == 0:
            log(f"        [{tag}] {i+1}/{len(samples)} ({time.time()-t0:.0f}s)")

    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    log(f"        [{tag}] done -> X={X.shape}  ({time.time()-t0:.0f}s)")
    return X, y


# ============================================================
# DATASET / MODEL
# ============================================================

class ArrayDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.tensor(int(self.y[i]), dtype=torch.long)


class ESPFiCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(CSI_CHANNELS, 16, 3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def evaluate(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            total += criterion(out, yb).item() * xb.size(0)
            n += xb.size(0)
            y_pred.extend(out.argmax(1).cpu().numpy())
            y_true.extend(yb.cpu().numpy())
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return (total / n,
            accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro", zero_division=0),
            y_true, y_pred)


# ============================================================
# SPLIT
# ============================================================

def split_train_val(samples, val_ratio=0.10):
    """
    Stratified by (class) across all participants.
    Since the goal is deployment, we do NOT hold out any participant.
    This means val is NOT participant-disjoint — it is only used for
    early stopping and scheduler, not for reporting generalization.
    """
    labels = [s["label"] for s in samples]
    train, val = train_test_split(
        samples, test_size=val_ratio, random_state=SEED, stratify=labels
    )
    log(f"[split] train={len(train)} val={len(val)} "
        f"(no held-out participant)")
    return train, val


def print_dist(samples, name):
    log(f"[dist] {name}:")
    for aid, aname in ACTIVITIES.items():
        c = sum(1 for s in samples if s["activity"] == aid)
        log(f"        {aid}: {aname:<10} {c}")


# ============================================================
# MAIN
# ============================================================

def main():
    log("=" * 60)
    log("ESP-Fi HAR — FINAL MODEL (deployment)")
    log("=" * 60)
    log(f"[cfg] SG={SG_ENABLED} w={SG_WINDOW} p={SG_POLYORDER}")
    log(f"[cfg] PCA={USE_PCA} k={PCA_K}")
    log(f"[cfg] epochs={MAX_EPOCHS} patience={EARLY_STOPPING_PATIENCE}")
    log(f"[cfg] aug_multiplier={CLASS_AUG_MULTIPLIER}")
    log(f"[cfg] val_ratio={VALIDATION_RATIO}")

    set_seed(SEED)

    samples = find_samples(DATA_ROOT)
    print_dist(samples, "all")

    train_s, val_s = split_train_val(samples, VALIDATION_RATIO)
    print_dist(train_s, "train")
    print_dist(val_s, "val")

    pca_mean, pca_comps = None, None
    if USE_PCA:
        log("[pca] fitting on ALL training samples ...")
        csis = []
        for s in train_s:
            x = load_csi(s["path"])
            if SG_ENABLED:
                x = savgol_csi(x, SG_WINDOW, SG_POLYORDER)
            csis.append(x)
        pca_mean, pca_comps = fit_pca(csis, PCA_K)
        log(f"[pca] mean={pca_mean.shape} comps={pca_comps.shape}")

    log("[build] train (with augmentation) ...")
    X_tr, y_tr = build_tensors(train_s, pca_mean, pca_comps, True, tag="train")
    log("[build] val (no augmentation) ...")
    X_va, y_va = build_tensors(val_s, pca_mean, pca_comps, False, tag="val")

    train_ds = ArrayDataset(X_tr, y_tr)
    val_ds = ArrayDataset(X_va, y_va)

    weights = np.array([SAMPLING_WEIGHTS[CLASS_NAMES[int(l)]] for l in y_tr],
                       dtype=np.float64)
    sampler = WeightedRandomSampler(torch.from_numpy(weights).double(),
                                    num_samples=len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=0)

    device = torch.device("cpu")
    model = ESPFiCNN(NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[model] params={n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PATIENCE)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    best_path = os.path.join(OUTPUT_DIR, "final_model.pth")

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        running, n_seen, correct = 0.0, 0, 0
        t0 = time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
            n_seen += xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()

        tr_loss, tr_acc = running / n_seen, correct / n_seen
        va_loss, va_acc, va_f1, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(va_f1)

        log(f"[ep {epoch+1:03d}/{MAX_EPOCHS}] "
            f"tr loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)")

        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_val_acc = va_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            no_improve = 0
            log("             * best so far")
        else:
            no_improve += 1
            if no_improve >= EARLY_STOPPING_PATIENCE:
                log(f"[stop] early stopping at epoch {epoch+1}")
                break

    # ---------- Final eval on val with best state ----------
    model.load_state_dict(best_state)
    va_loss, va_acc, va_f1, y_true, y_pred = evaluate(
        model, val_loader, criterion, device
    )
    log("=" * 60)
    log(f"[best] epoch={best_epoch} val_f1={best_val_f1:.4f} val_acc={best_val_acc:.4f}")
    log(f"[final val] loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f}")
    log("=" * 60)

    if RUN_FINAL_EVAL_ON_VAL:
        log("Validation classification report (NOT a generalization estimate):")
        log(classification_report(y_true, y_pred,
                                  labels=list(range(NUM_CLASSES)),
                                  target_names=CLASS_NAMES,
                                  digits=4, zero_division=0))
        log("Validation confusion matrix (rows=actual, cols=predicted):")
        log(str(confusion_matrix(y_true, y_pred,
                                 labels=list(range(NUM_CLASSES)))))

    # ---------- Save checkpoint ----------
    ckpt = {
        "model_state_dict": best_state,
        "epoch": best_epoch,
        "validation_f1": float(best_val_f1),
        "validation_accuracy": float(best_val_acc),
        "input_shape": (CSI_CHANNELS, STFT_FREQ_BINS, STFT_TIME_FRAMES),
        "dwt_wavelet": DWT_WAVELET,
        "dwt_level": DWT_LEVEL,
        "stft_nperseg": STFT_NPERSEG,
        "stft_noverlap": STFT_NOVERLAP,
        "stft_nfft": STFT_NFFT,
        "sg_enabled": bool(SG_ENABLED),
        "sg_window": int(SG_WINDOW),
        "sg_polyorder": int(SG_POLYORDER),
        "pca_enabled": bool(USE_PCA),
        "pca_k": int(PCA_K) if USE_PCA else 0,
        "pca_mean": (pca_mean if pca_mean is not None
                     else np.zeros(CSI_SUBCARRIERS, dtype=np.float32)),
        "pca_components": (pca_comps if pca_comps is not None
                           else np.zeros((0, CSI_SUBCARRIERS), dtype=np.float32)),
        "csi_subcarriers_after_pca": CSI_SUBCARRIERS,
        "pca_mode": "inverse_transform_to_52",
        "trained_on": "all_participants",
        "num_train_originals": len(train_s),
        "num_train_augmented": int(len(X_tr)),
        "note": ("Deployment model. Trained on all 8 participants. "
                 "For honest generalization estimate, report the LOSO "
                 "number from train_ensemble.py (74.6% ± 4.8%)."),
    }
    torch.save(ckpt, best_path)
    log(f"[save] checkpoint -> {os.path.abspath(best_path)}")

    # ---------- Save run summary ----------
    summary_path = os.path.join(OUTPUT_DIR, "training_summary.txt")
    with open(summary_path, "w") as f:
        f.write("ESP-Fi HAR — FINAL deployment model\n")
        f.write("=" * 60 + "\n")
        f.write(f"SG enabled: {SG_ENABLED} window={SG_WINDOW} poly={SG_POLYORDER}\n")
        f.write(f"PCA enabled: {USE_PCA} k={PCA_K}\n")
        f.write(f"Aug multiplier: {CLASS_AUG_MULTIPLIER}\n")
        f.write(f"Train originals: {len(train_s)}\n")
        f.write(f"Train augmented: {len(X_tr)}\n")
        f.write(f"Val samples:     {len(val_s)}\n")
        f.write(f"Best epoch:      {best_epoch}\n")
        f.write(f"Best val f1:     {best_val_f1:.4f}\n")
        f.write(f"Best val acc:    {best_val_acc:.4f}\n\n")
        f.write("NOTE: This validation is class-stratified but NOT "
                "participant-disjoint.\n")
        f.write("It is used only for early stopping, not as a "
                "generalization estimate.\n")
        f.write("Report the LOSO number from train_ensemble.py for that.\n\n")
        f.write(classification_report(y_true, y_pred,
                                      labels=list(range(NUM_CLASSES)),
                                      target_names=CLASS_NAMES,
                                      digits=4, zero_division=0))
        f.write("\n")
        f.write(str(confusion_matrix(y_true, y_pred,
                                     labels=list(range(NUM_CLASSES)))))
    log(f"[save] summary -> {os.path.abspath(summary_path)}")


if __name__ == "__main__":
    main()