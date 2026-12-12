#!/usr/bin/env python3
"""
Tier 1.3: Sends the full 224-trial untouched Seed 666 test split through the real ESP32-S3
(/dev/ttyACM0) in both FP32 and INT8, logging exact per-trial on-chip timing, accuracy,
Fall Recall/Precision, and agreement + max logit difference against PyTorch FP32.
"""

import os
import json
import time
import struct
import select
import fcntl
import termios
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from run_rigorous_benchmarks import build_model, wilson_ci, CLASS_NAMES

SERIAL_DEV = "/dev/ttyACM0"
MAIN_CACHE = "./cache/espfi_audited_11ch_cache.npz"
CKPT_PATH = "./model_out/rigorous_audit/best_audited_seed666.pth"
OUT_JSON = "./model_out/rigorous_audit/t1_onchip_224_esp32s3.json"


def open_serial(dev, baud_const):
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = (termios.CS8 | termios.CREAD | termios.CLOCAL) & ~termios.HUPCL
    attrs[3] = 0
    attrs[4] = baud_const
    attrs[5] = baud_const
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    return fd


def write_all(fd, data):
    view = memoryview(data)
    sent = 0
    while sent < len(data):
        _, w, _ = select.select([], [fd], [], 2.0)
        if not w:
            raise TimeoutError("Serial write timeout")
        try:
            n = os.write(fd, view[sent:sent + 4096])
            sent += n
        except BlockingIOError:
            continue


def read_json_line(fd, timeout_s=20.0):
    buf = bytearray()
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r, _, _ = select.select([fd], [], [], 0.2)
        if not r:
            continue
        try:
            c = os.read(fd, 4096)
            if not c:
                continue
            buf.extend(c)
            while b"\n" in buf:
                nl = buf.find(b"\n")
                line = bytes(buf[:nl]).strip()
                del buf[:nl + 1]
                if line.startswith(b"{") and line.endswith(b"}"):
                    return json.loads(line.decode("utf-8"))
        except OSError:
            continue
    raise TimeoutError(f"Timeout waiting for JSON reply; partial={bytes(buf[:120])}")


def main():
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    te_idx = ckpt["test_idx"]
    d = np.load(MAIN_CACHE)
    X_te = np.ascontiguousarray(d["X"][te_idx, :8], dtype=np.float32)
    y_te = d["y"][te_idx].astype(np.int64)
    N = len(y_te)

    # PyTorch FP32 reference predictions & logits
    model = build_model("multimodal", 8)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(X_te)).numpy()
    pt_preds = pt_logits.argmax(axis=1)
    print(f"PyTorch FP32 reference (N={N}): Acc={accuracy_score(y_te, pt_preds)*100:.2f}%, F1={f1_score(y_te, pt_preds, average='macro'):.4f}", flush=True)

    # Reset ESP32-S3 at 115200 and wait for READY_921600 banner
    fd = open_serial(SERIAL_DEV, termios.B115200)
    TIOCM_DTR, TIOCM_RTS = 0x002, 0x004
    fcntl.ioctl(fd, termios.TIOCMBIC, struct.pack("I", TIOCM_DTR))
    fcntl.ioctl(fd, termios.TIOCMBIS, struct.pack("I", TIOCM_RTS))
    time.sleep(0.1)
    fcntl.ioctl(fd, termios.TIOCMBIC, struct.pack("I", TIOCM_RTS))

    banner = b""
    t0 = time.time()
    while time.time() - t0 < 12.0:
        r, _, _ = select.select([fd], [], [], 0.3)
        if r:
            try:
                banner += os.read(fd, 4096)
            except OSError:
                pass
            if b"READY_921600" in banner:
                break
    if b"READY_921600" not in banner:
        os.close(fd)
        raise RuntimeError(f"ESP32-S3 did not emit READY_921600! Got: {banner[-300:]}")
    for line in banner.decode("utf-8", errors="replace").splitlines():
        if "ONCHIP_EVAL" in line:
            print("ESP32:", line, flush=True)

    time.sleep(0.25)
    attrs = termios.tcgetattr(fd)
    attrs[4] = termios.B921600
    attrs[5] = termios.B921600
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)

    fp32_logits_all = np.zeros((N, 7), dtype=np.float32)
    int8_logits_all = np.zeros((N, 7), dtype=np.float32)
    fp32_times = []
    int8_times = []
    retries = 0

    t_run = time.time()
    for i in range(N):
        raw_bytes = X_te[i].tobytes()
        words = np.frombuffer(raw_bytes, dtype=np.uint32)
        chk = int(np.bitwise_xor.reduce(words))
        frame = b"\xAA\x55" + struct.pack("<H", i) + raw_bytes + struct.pack("<I", chk)

        rep = None
        for attempt in range(3):
            termios.tcflush(fd, termios.TCIFLUSH)
            write_all(fd, frame)
            try:
                rep = read_json_line(fd, timeout_s=20.0)
                if "err" not in rep and rep.get("idx") == i:
                    break
            except Exception as e:
                retries += 1
                time.sleep(0.2)
        if rep is None or "err" in rep:
            os.close(fd)
            raise RuntimeError(f"Failed trial {i}: {rep}")

        fp32_logits_all[i] = np.asarray(rep["fp32"], dtype=np.float32)
        int8_logits_all[i] = np.asarray(rep["int8"], dtype=np.float32)
        fp32_times.append(float(rep["fp32_ms"]))
        int8_times.append(float(rep["int8_ms"]))

        if (i + 1) % 16 == 0 or (i + 1) == N:
            p_f = fp32_logits_all[:i+1].argmax(1)
            p_q = int8_logits_all[:i+1].argmax(1)
            print(
                f"  [{i+1:3d}/{N}] FP32={accuracy_score(y_te[:i+1], p_f)*100:5.2f}% ({np.mean(fp32_times):.1f}ms) | "
                f"INT8={accuracy_score(y_te[:i+1], p_q)*100:5.2f}% ({np.mean(int8_times):.1f}ms) | "
                f"elapsed={time.time()-t_run:.0f}s",
                flush=True
            )

    os.close(fd)

    fp32_preds = fp32_logits_all.argmax(1)
    int8_preds = int8_logits_all.argmax(1)

    def summarize(preds, logits, times):
        k_f = int(np.sum((y_te == 1) & (preds == 1)))
        n_f = int(np.sum(y_te == 1))
        p_f = int(np.sum(preds == 1))
        return {
            "n_trials": N,
            "acc": float(accuracy_score(y_te, preds)),
            "f1_macro": float(f1_score(y_te, preds, average="macro", zero_division=0)),
            "agreement_vs_pytorch": float(np.mean(preds == pt_preds)),
            "max_abs_logit_diff_vs_pytorch": float(np.max(np.abs(logits - pt_logits))),
            "mean_abs_logit_diff_vs_pytorch": float(np.mean(np.abs(logits - pt_logits))),
            "fall_recall": float(k_f / n_f),
            "fall_recall_wilson_95": list(wilson_ci(k_f, n_f)),
            "fall_prec": float(k_f / p_f) if p_f > 0 else 0.0,
            "latency_mean_ms": float(np.mean(times)),
            "latency_sd_ms": float(np.std(times, ddof=1)),
            "latency_p50_ms": float(np.percentile(times, 50)),
            "latency_p95_ms": float(np.percentile(times, 95)),
            "latency_min_ms": float(np.min(times)),
            "latency_max_ms": float(np.max(times)),
            "confusion_matrix": confusion_matrix(y_te, preds, labels=list(range(7))).tolist(),
        }

    out = {
        "hardware": "ESP32-S3 (QFN56 rev v0.2, 240 MHz, 8 MB Octal PSRAM)",
        "checkpoint": CKPT_PATH,
        "test_n": N,
        "retries": retries,
        "pytorch_fp32_acc": float(accuracy_score(y_te, pt_preds)),
        "pytorch_fp32_f1": float(f1_score(y_te, pt_preds, average="macro")),
        "onchip_fp32": summarize(fp32_preds, fp32_logits_all, fp32_times),
        "onchip_int8": summarize(int8_preds, int8_logits_all, int8_times),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE in {time.time()-t_run:.1f}s] Saved -> {OUT_JSON}", flush=True)
    print("  On-Chip FP32:", json.dumps({k: v for k, v in out["onchip_fp32"].items() if k != "confusion_matrix"}))
    print("  On-Chip INT8:", json.dumps({k: v for k, v in out["onchip_int8"].items() if k != "confusion_matrix"}))


if __name__ == "__main__":
    main()
