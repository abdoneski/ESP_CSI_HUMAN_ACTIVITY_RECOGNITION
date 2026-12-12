#!/usr/bin/env python3
"""
csi_visualize.py

Generate real figures for the WiFi CSI HAR presentation from an example
.mat file containing a (950, 52) real-valued CSI amplitude matrix.

Pipeline reproduced (matching the live pipeline):
    raw (950, 52)
      -> per-subcarrier z-score normalization
      -> np.diff along time           -> (949, 52)
      -> DWT db4 level 3 (MRA, bands reconstructed to length 949)
      -> STFT (Hann, nperseg=64, noverlap=32, nfft=64, boundary=None)
         on 6 signals: amplitude, difference, cA3, cD3, cD2, cD1
      -> magnitude, average over 52 subcarriers, log1p, per-map normalize
      -> (6, 33, 28)

Usage:
    python csi_visualize.py example.mat
    python csi_visualize.py example.mat --var csi_amp --outdir figures
"""

import argparse
import base64
import io
import os
import sys

import numpy as np
import scipy.io as sio

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
except ImportError:
    sys.exit("matplotlib is required:  pip install matplotlib")

try:
    import pywt
except ImportError:
    sys.exit("PyWavelets is required:  pip install PyWavelets")

try:
    from scipy.signal import stft as scipy_stft
except ImportError:
    sys.exit("scipy is required:  pip install scipy")


# ------------------------------------------------------------------
# theme  (matches the presentation)
# ------------------------------------------------------------------
BG     = "#0a1120"
FG     = "#e9eff9"
MUTED  = "#94a8c4"
DIM    = "#6b7f9c"
LINE   = "#1e293b"

CYAN   = "#00AEEF"
TEAL   = "#2dd4bf"
VIOLET = "#a78bfa"
ORANGE = "#fb923c"

BAND_COLORS = {"cA3": CYAN, "cD3": TEAL, "cD2": VIOLET, "cD1": ORANGE}
BAND_ORDER  = ["cA3", "cD3", "cD2", "cD1"]

CMAP = LinearSegmentedColormap.from_list("csi", [
    "#050a14", "#0a1a30", "#0a3a6e", "#005BBB",
    "#00AEEF", "#6fe0ff", "#ffffff",
])

plt.rcParams.update({
    "figure.facecolor":  BG,
    "savefig.facecolor": BG,
    "axes.facecolor":    BG,
    "axes.edgecolor":    LINE,
    "axes.labelcolor":   MUTED,
    "axes.titlecolor":   FG,
    "text.color":        FG,
    "xtick.color":       DIM,
    "ytick.color":       DIM,
    "grid.color":        LINE,
    "font.family":       "monospace",
    "font.size":         10,
})


# ------------------------------------------------------------------
# load
# ------------------------------------------------------------------
def load_csi(path, var_name=None):
    """Return a (950, 52) float64 array from the .mat file."""
    mat = sio.loadmat(path)

    if var_name is not None:
        if var_name not in mat:
            keys = [k for k in mat if not k.startswith("__")]
            raise KeyError(f"'{var_name}' not found. Available: {keys}")
        arr = mat[var_name]
        print(f"  variable: '{var_name}'  shape={arr.shape}")
    else:
        cands = [(k, v) for k, v in mat.items()
                 if not k.startswith("__")
                 and isinstance(v, np.ndarray) and v.ndim == 2]
        if not cands:
            raise ValueError("No 2-D array found in the .mat file.")
        cands.sort(key=lambda kv: abs(kv[1].shape[0] - 950)
                                 + abs(kv[1].shape[1] - 52))
        name, arr = cands[0]
        print(f"  variable: '{name}'  shape={arr.shape}")

    if np.iscomplexobj(arr):
        print("  complex input -> using magnitude")
        arr = np.abs(arr)

    if arr.shape == (52, 950):
        arr = arr.T
        print("  transposed -> (950, 52)")

    if arr.shape != (950, 52):
        raise ValueError(f"Expected (950, 52), got {arr.shape}")

    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        print("  warning: non-finite values -> replaced with 0")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


# ------------------------------------------------------------------
# preprocessing (matches the live pipeline)
# ------------------------------------------------------------------
def preprocess(csi):
    """Normalize -> difference -> DWT(db4, level 3)."""
    # 1) per-subcarrier z-score
    mu = csi.mean(axis=0, keepdims=True)
    sd = csi.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    csi_norm = (csi - mu) / sd

    # 2) first-order temporal difference
    csi_diff = np.diff(csi_norm, axis=0)          # (949, 52)

    # 3) DWT with reconstruction (MRA) so each band keeps ~the original length
    N = csi_diff.shape[0]
    coeffs = pywt.wavedec(csi_diff, "db4", level=3, axis=0)
    # coeffs = [cA3, cD3, cD2, cD1]
    bands = {}
    for i, name in enumerate(BAND_ORDER):
        z = [np.zeros_like(c) for c in coeffs]
        z[i] = coeffs[i]
        rec = pywt.waverec(z, "db4", axis=0)
        bands[name] = rec[:N]

    return csi_norm, csi_diff, bands


def stft_map(signal):
    """(N, 52) -> (33, 28) averaged, log1p'd, normalized STFT magnitude map."""
    maps = []
    for s in range(signal.shape[1]):
        _, _, Z = scipy_stft(
            signal[:, s],
            window="hann",
            nperseg=64,
            noverlap=32,
            nfft=64,
            boundary=None,          # <- keeps frame count at 28
        )
        maps.append(np.abs(Z))
    avg = np.stack(maps, axis=0).mean(axis=0)      # (33, 28)
    avg = np.log1p(avg)
    mn, mx = avg.min(), avg.max()
    if mx - mn > 1e-9:
        avg = (avg - mn) / (mx - mn)
    return avg


def build_tensor(csi_norm, csi_diff, bands):
    """Return (6, 33, 28) and the channel names."""
    signals = [
        ("amplitude",  csi_norm),
        ("difference", csi_diff),
        ("cA3",        bands["cA3"]),
        ("cD3",        bands["cD3"]),
        ("cD2",        bands["cD2"]),
        ("cD1",        bands["cD1"]),
    ]
    maps = [stft_map(s) for _, s in signals]
    return np.stack(maps, axis=0), [n for n, _ in signals]


# ------------------------------------------------------------------
# figure helpers
# ------------------------------------------------------------------
def _save(fig, outpath, b64_dpi):
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor=BG)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=b64_dpi,
                bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved {outpath}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ------------------------------------------------------------------
# 1. raw CSI heatmap  (Section 11)
# ------------------------------------------------------------------
def fig_raw_heatmap(csi, outpath, b64_dpi):
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(csi, aspect="auto", origin="upper",
                   cmap=CMAP, interpolation="nearest")
    ax.set_xlabel("subcarrier index")
    ax.set_ylabel("time sample")
    ax.set_title("Raw CSI amplitude  ·  950 × 52", pad=12)
    ax.tick_params(colors=DIM)
    for sp in ax.spines.values():
        sp.set_color(LINE)

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("amplitude", color=MUTED)
    cbar.ax.tick_params(colors=DIM)
    cbar.outline.set_edgecolor(LINE)

    fig.tight_layout()
    return _save(fig, outpath, b64_dpi)


# ------------------------------------------------------------------
# 2. DWT bands  (Section 13)
# ------------------------------------------------------------------
def fig_dwt_bands(csi_diff, bands, outpath, b64_dpi):
    # representative subcarrier = highest temporal variance in the difference
    s = int(np.argmax(csi_diff.var(axis=0)))

    fig, axes = plt.subplots(5, 1, figsize=(11, 8), sharex=True)

    axes[0].plot(csi_diff[:, s], color=FG, lw=0.8)
    axes[0].set_ylabel("diff", color=MUTED, fontsize=9)
    axes[0].set_title(
        f"DWT decomposition  ·  db4  ·  level 3  ·  subcarrier {s}",
        pad=12,
    )

    for ax, name in zip(axes[1:], BAND_ORDER):
        ax.plot(bands[name][:, s], color=BAND_COLORS[name], lw=0.9)
        ax.set_ylabel(name, color=BAND_COLORS[name], fontsize=11)

    axes[-1].set_xlabel("time sample")

    for ax in axes:
        ax.grid(True, alpha=0.12)
        ax.tick_params(colors=DIM)
        for sp in ax.spines.values():
            sp.set_color(LINE)

    fig.tight_layout()
    return _save(fig, outpath, b64_dpi)


# ------------------------------------------------------------------
# 3. STFT spectrogram  (Section 14)
# ------------------------------------------------------------------
def fig_stft(csi_diff, tensor, names, outpath, b64_dpi, channel="difference"):
    idx = names.index(channel)
    m   = tensor[idx]
    src = csi_diff.mean(axis=1)          # 1-D reference for the top panel

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7),
        gridspec_kw={"height_ratios": [1, 3]},
    )

    ax1.plot(src, color=TEAL, lw=0.7)
    ax1.set_ylabel("amplitude", color=MUTED, fontsize=9)
    ax1.set_title(
        f"STFT  ·  {channel} channel  ·  Hann · nperseg=64 · noverlap=32",
        pad=12,
    )
    ax1.grid(True, alpha=0.12)
    ax1.tick_params(colors=DIM)
    for sp in ax1.spines.values():
        sp.set_color(LINE)

    im = ax2.imshow(m, aspect="auto", origin="lower", cmap=CMAP)
    ax2.set_xlabel("time frame  →")
    ax2.set_ylabel("frequency bin  ↑")
    ax2.tick_params(colors=DIM)
    for sp in ax2.spines.values():
        sp.set_color(LINE)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.025, pad=0.015)
    cbar.set_label("normalized magnitude", color=MUTED, fontsize=9)
    cbar.ax.tick_params(colors=DIM)
    cbar.outline.set_edgecolor(LINE)

    fig.tight_layout()
    return _save(fig, outpath, b64_dpi)


# ------------------------------------------------------------------
# 4. six-channel tensor  (Section 15)
# ------------------------------------------------------------------
def fig_tensor(tensor, names, outpath, b64_dpi):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    axes = axes.flatten()

    for i, (ax, name) in enumerate(zip(axes, names)):
        ax.imshow(tensor[i], aspect="auto", origin="lower", cmap=CMAP)
        ax.set_title(f"ch {i+1}  ·  {name}", fontsize=11, pad=8)
        ax.set_xticks([0, 13, 27])
        ax.set_yticks([0, 16, 32])
        ax.tick_params(colors=DIM, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(LINE)
        if i >= 3:
            ax.set_xlabel("time frame", fontsize=8)
        if i % 3 == 0:
            ax.set_ylabel("freq bin", fontsize=8)

    fig.suptitle("Six-channel CNN input  ·  (6, 33, 28)",
                 fontsize=14, y=0.99)
    fig.tight_layout()
    return _save(fig, outpath, b64_dpi)


# ------------------------------------------------------------------
# html snippet writer
# ------------------------------------------------------------------
def write_html(snippets, path):
    blocks = []
    for section, b64 in snippets:
        blocks.append(
            f"<!-- ===== {section} ===== -->\n"
            f'<img src="data:image/png;base64,{b64}"\n'
            f'     alt="{section}"\n'
            f'     style="width:100%;border-radius:10px;display:block">'
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(blocks))
    print(f"  wrote {path}")


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Generate real CSI figures for the presentation."
    )
    ap.add_argument("mat",
                    help="path to the example .mat file")
    ap.add_argument("--var", default=None,
                    help="variable name inside the .mat "
                         "(auto-detected if omitted)")
    ap.add_argument("--outdir", default="csi_figures",
                    help="output directory (default: csi_figures)")
    ap.add_argument("--b64-dpi", type=int, default=120,
                    help="DPI for the base64-embedded versions")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print(f"[1/4] loading {args.mat}")
    csi = load_csi(args.mat, args.var)

    print("[2/4] preprocessing  (z-score -> diff -> DWT db4 level 3)")
    csi_norm, csi_diff, bands = preprocess(csi)

    print("[3/4] building the (6, 33, 28) tensor")
    tensor, names = build_tensor(csi_norm, csi_diff, bands)
    print(f"      tensor shape: {tensor.shape}")
    np.save(os.path.join(args.outdir, "csi_tensor.npy"), tensor)

    print("[4/4] rendering figures")
    snippets = []

    b64 = fig_raw_heatmap(
        csi,
        os.path.join(args.outdir, "11_raw_csi_heatmap.png"),
        args.b64_dpi,
    )
    snippets.append(("Section 11 · raw CSI heatmap", b64))

    b64 = fig_dwt_bands(
        csi_diff, bands,
        os.path.join(args.outdir, "13_dwt_bands.png"),
        args.b64_dpi,
    )
    snippets.append(("Section 13 · DWT bands", b64))

    b64 = fig_stft(
        csi_diff, tensor, names,
        os.path.join(args.outdir, "14_stft_spectrogram.png"),
        args.b64_dpi,
    )
    snippets.append(("Section 14 · STFT spectrogram", b64))

    b64 = fig_tensor(
        tensor, names,
        os.path.join(args.outdir, "15_six_channel_tensor.png"),
        args.b64_dpi,
    )
    snippets.append(("Section 15 · six-channel tensor", b64))

    write_html(snippets, os.path.join(args.outdir, "html_snippets.html"))

    print("\ndone.")
    print(f"  figures  -> {args.outdir}/")
    print(f"  tensor   -> {args.outdir}/csi_tensor.npy")
    print(f"  snippets -> {args.outdir}/html_snippets.html")


if __name__ == "__main__":
    main()