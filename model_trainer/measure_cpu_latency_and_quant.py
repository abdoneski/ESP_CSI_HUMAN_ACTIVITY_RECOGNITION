#!/usr/bin/env python3
"""
Fast Host/Gateway Benchmark on Named CPU:
  1. 8-channel Python feature extraction latency (mean ± sd, p95 over 50 trials)
  2. CSIMultimodalNet FP32 PyTorch vs ONNX Runtime FP32 vs PyTorch Dynamic INT8 vs C INT8
  3. Exact accuracy on 224 untouched test samples of best_audited_seed666.pth
"""
import os
import sys
import time
import platform
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score

from build_audited_cache import discover_csv_samples, _parse_csv, extract_features_from_iq, CSI_TIME
from run_rigorous_benchmarks import CSIMultimodalNet

CKPT_PATH = "./model_out/rigorous_audit/best_audited_seed666.pth"
CACHE_PATH = "./cache/espfi_audited_11ch_cache.npz"
ONNX_TMP = "./model_out/rigorous_audit/best_audited_seed666.onnx"


def get_cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def main():
    cpu_name = get_cpu_name()
    print(f"Named Host/Gateway CPU: {cpu_name} | Python {sys.version.split()[0]} | PyTorch {torch.__version__} | ORT {ort.__version__}")

    d = np.load(CACHE_PATH)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    te_idx = ckpt["test_idx"]
    X_te = torch.from_numpy(np.ascontiguousarray(d["X"][te_idx, :8]))
    y_te = d["y"][te_idx]

    model_fp32 = CSIMultimodalNet(8, 7)
    model_fp32.load_state_dict(ckpt["model_state_dict"])
    model_fp32.eval()

    # Export ONNX for ORT latency benchmark
    torch.onnx.export(
        model_fp32, X_te[:1], ONNX_TMP,
        input_names=["csi_tensor"], output_names=["logits"],
        opset_version=14, dynamo=False
    )
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    ort_sess_1 = ort.InferenceSession(ONNX_TMP, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    sess_opts4 = ort.SessionOptions()
    sess_opts4.intra_op_num_threads = 4
    ort_sess_4 = ort.InferenceSession(ONNX_TMP, sess_options=sess_opts4, providers=["CPUExecutionProvider"])

    # PyTorch Dynamic INT8 quantization
    model_int8 = torch.ao.quantization.quantize_dynamic(model_fp32, {nn.Linear, nn.GRU}, dtype=torch.qint8)

    with torch.no_grad():
        p_fp32 = model_fp32(X_te).argmax(1).numpy()
        p_int8 = model_int8(X_te).argmax(1).numpy()
    p_ort = np.array([ort_sess_4.run(None, {"csi_tensor": X_te[i:i+1].numpy()})[0].argmax(1)[0] for i in range(len(X_te))])

    fp32_p = "./model_out/rigorous_audit/tmp_fp32.pt"
    int8_p = "./model_out/rigorous_audit/tmp_int8.pt"
    torch.save(model_fp32.state_dict(), fp32_p)
    torch.save(model_int8.state_dict(), int8_p)
    sz_fp32 = os.path.getsize(fp32_p) / 1024.0
    sz_int8 = os.path.getsize(int8_p) / 1024.0
    sz_onnx = os.path.getsize(ONNX_TMP) / 1024.0
    os.remove(fp32_p); os.remove(int8_p)

    print(f"\n[Accuracy & Footprint on 224 Untouched Test Samples]")
    print(f"  PyTorch FP32 : Acc={accuracy_score(y_te, p_fp32)*100:.2f}%, F1={f1_score(y_te, p_fp32, average='macro'):.4f}, State={sz_fp32:.1f} KB")
    print(f"  ONNX FP32    : Acc={accuracy_score(y_te, p_ort)*100:.2f}%, F1={f1_score(y_te, p_ort, average='macro'):.4f}, Size={sz_onnx:.1f} KB")
    print(f"  PyTorch INT8 : Acc={accuracy_score(y_te, p_int8)*100:.2f}%, F1={f1_score(y_te, p_int8, average='macro'):.4f}, State={sz_int8:.1f} KB")

    # Feature extraction timing (50 raw CSV matrices)
    samples = discover_csv_samples("./ESP-Fi_dataset")
    iqs = []
    for s in samples[:50]:
        raw_all, _ = _parse_csv(s["path"])
        arr = raw_all[:CSI_TIME]
        iqs.append((arr[:, 0::2], arr[:, 1::2]))
    fe_ms = []
    for im, re_ in iqs:
        t0 = time.perf_counter()
        _ = extract_features_from_iq(im, re_, include_controls=False)
        fe_ms.append((time.perf_counter() - t0) * 1000.0)
    print(f"\n[8-Channel Feature Extraction Latency (Python/SciPy/PyWavelets, N=50)]")
    print(f"  Mean = {np.mean(fe_ms):.2f} ± {np.std(fe_ms, ddof=1):.2f} ms | Median = {np.median(fe_ms):.2f} ms | p95 = {np.percentile(fe_ms, 95):.2f} ms")

    # Inference timing (200 trials, warmup 20)
    prev_th = torch.get_num_threads()
    for n_th, sess in [(1, ort_sess_1), (4, ort_sess_4)]:
        torch.set_num_threads(n_th)
        x1 = X_te[:1]
        x1_np = x1.numpy()
        for _ in range(20):
            with torch.no_grad():
                _ = model_fp32(x1)
                _ = model_int8(x1)
            _ = sess.run(None, {"csi_tensor": x1_np})

        t_pt, t_i8, t_ort = [], [], []
        for i in range(200):
            xi = X_te[i:i+1]
            xi_np = xi.numpy()
            t0 = time.perf_counter()
            with torch.no_grad(): _ = model_fp32(xi)
            t_pt.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            with torch.no_grad(): _ = model_int8(xi)
            t_i8.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = sess.run(None, {"csi_tensor": xi_np})
            t_ort.append((time.perf_counter() - t0) * 1000.0)

        print(f"\n[Inference Latency ({n_th} thread(s), N=200)]")
        print(f"  PyTorch FP32 : {np.mean(t_pt):.2f} ± {np.std(t_pt, ddof=1):.2f} ms (p95={np.percentile(t_pt, 95):.2f} ms)")
        print(f"  PyTorch INT8 : {np.mean(t_i8):.2f} ± {np.std(t_i8, ddof=1):.2f} ms (p95={np.percentile(t_i8, 95):.2f} ms)")
        print(f"  ONNX RT FP32 : {np.mean(t_ort):.2f} ± {np.std(t_ort, ddof=1):.2f} ms (p95={np.percentile(t_ort, 95):.2f} ms)")
    torch.set_num_threads(prev_th)


if __name__ == "__main__":
    main()
