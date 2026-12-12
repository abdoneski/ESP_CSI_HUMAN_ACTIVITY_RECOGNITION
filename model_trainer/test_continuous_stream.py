#!/usr/bin/env python3
"""
Continuous Unsegmented Sliding-Window Deployment Simulation on Real ESP-Fi CSI Streams:
  Concatenates real unseen test-set raw I/Q recordings (walk -> turn -> fall -> squat -> jump -> run -> arm_wave)
  into a 66.5-second (6,650-packet) continuous stream, runs sliding-window inference every 500ms (50 packets)
  with 9.5s (950-pkt) and 5.0s-padded windows using ONNX Runtime, and measures:
    - Transition detection latency (time from true activity onset to first correct transition)
    - Step-by-step prediction timeline & stability
    - End-to-end per-tick latency (extraction + inference) on Intel Core i5-8350U
"""
import os
import time
import numpy as np
import onnxruntime as ort

from build_audited_cache import discover_csv_samples, _parse_csv, extract_features_from_iq, CSI_TIME, ACTIVITIES
CLASS_NAMES = [ACTIVITIES[k] for k in sorted(ACTIVITIES)]

CKPT_PATH = "./model_out/rigorous_audit/best_audited_seed666.pth"
ONNX_PATH = "./model_out/rigorous_audit/best_audited_seed666.onnx"


def main():
    import torch
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    te_idx = set(ckpt["test_idx"].tolist())
    samples = discover_csv_samples("./ESP-Fi_dataset")

    # Select 1 unseen test trial per activity in sequence:
    # walk(3) -> turn(4) -> fall(2) -> squat(6) -> jump(5) -> run(1) -> arm_wave(7)
    order = [3, 4, 2, 6, 5, 1, 7]
    chosen = {}
    for idx in sorted(te_idx):
        act = samples[idx]["activity"]
        if act not in chosen:
            chosen[act] = (idx, samples[idx])

    stream_chunks = []
    segment_bounds = []
    cur = 0
    for act in order:
        idx, s = chosen[act]
        raw_all, _ = _parse_csv(s["path"])
        seg = raw_all[:CSI_TIME]
        stream_chunks.append(seg)
        segment_bounds.append((cur, cur + len(seg), ACTIVITIES[act]))
        cur += len(seg)

    stream = np.vstack(stream_chunks)  # (6650, 104)
    print(f"Constructed continuous unsegmented stream: {len(stream)} packets ({len(stream)/100.0:.1f} s) from 7 unseen test trials")
    for st, en, name in segment_bounds:
        print(f"  [{st/100.0:4.1f}s - {en/100.0:4.1f}s] Ground Truth: {name}")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(ONNX_PATH, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # Evaluate sliding window (950 pkts = 9.5s) every 50 pkts (0.5s)
    stride = 50
    correct_center, total_windows = 0, 0
    tick_ms = []
    transition_delays = {}

    for end in range(CSI_TIME, len(stream) + 1, stride):
        start = end - CSI_TIME
        center = (start + end) // 2
        # Ground-truth label at window center & leading edge (last 2.5s)
        gt_center = [name for st, en, name in segment_bounds if st <= center < en][0]
        gt_lead = [name for st, en, name in segment_bounds if st <= (end - 1) < en][0]

        win = stream[start:end]
        t0 = time.perf_counter()
        feat = extract_features_from_iq(win[:, 0::2], win[:, 1::2], include_controls=False)
        logits = sess.run(None, {in_name: feat[None, ...]})[0][0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tick_ms.append(dt_ms)

        ex = np.exp(logits - np.max(logits))
        probs = ex / ex.sum()
        pred_idx = int(np.argmax(probs))
        pred_name = CLASS_NAMES[pred_idx]
        conf = float(probs[pred_idx])

        total_windows += 1
        if pred_name == gt_center:
            correct_center += 1

        # Track first time after a segment starts that pred matches leading ground truth
        for st, en, name in segment_bounds:
            if st < end <= en and pred_name == name and name not in transition_delays:
                transition_delays[name] = (end - st) / 100.0

        if (end // stride) % 4 == 0 or pred_name == "fall":
            print(f"  t={end/100.0:5.1f}s | lead={gt_lead:8s} | center={gt_center:8s} | pred={pred_name:8s} ({conf*100:5.1f}%) | {dt_ms:5.1f} ms")

    print("\n--- CONTINUOUS STREAM SUMMARY ---")
    print(f"Window-center accuracy over {total_windows} overlapping windows: {correct_center}/{total_windows} ({correct_center/total_windows*100:.2f}%)")
    print(f"Per-tick end-to-end latency (Extraction + ONNX 1-thread): {np.mean(tick_ms):.2f} ± {np.std(tick_ms, ddof=1):.2f} ms")
    print(f"Transition detection delays (seconds after new action onset): {transition_delays}")


if __name__ == "__main__":
    main()
