#!/usr/bin/env python3
"""
Host logger for Direct Two-Board ESP32-S3 -> ESP32-S3 Wi-Fi CSI Link Benchmark.
Reads 128-byte CRC16-CCITT binary CSI frames from RX (/dev/ttyACM1) over USB-Serial-JTAG,
computes exact RF packet loss, CSI delivery rate, inter-packet jitter (mean/SD/p50/p95/p99/max),
queue drops, CRC errors, RSSI distribution, and HT20 sig_mode breakdown.
"""

import os
import sys
import time
import json
import struct
import select
import termios
import argparse
import numpy as np

FRAME_LEN = 128
FMT = "<2BIIQbBH104bH"
assert struct.calcsize(FMT) == FRAME_LEN


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    return crc


def open_raw_serial(port: str):
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[0] = a[1] = a[3] = 0
    a[2] = (a[2] & ~(termios.PARENB | termios.CSTOPB | termios.CSIZE | termios.CRTSCTS | termios.HUPCL)) | termios.CS8 | termios.CREAD | termios.CLOCAL
    a[4] = a[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIFLUSH)
    return fd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM1")
    ap.add_argument("--duration", type=float, default=1200.0, help="Duration in seconds (default 1200 = 20 min)")
    ap.add_argument("--warmup", type=float, default=2.0, help="Warmup drain seconds before logging")
    ap.add_argument("--out", default="./model_out/rigorous_audit/t1_twoboard_s3_link_20min.json")
    args = ap.parse_args()

    fd = open_raw_serial(args.port)
    # Drain stale buffered bytes for warmup seconds so measurement starts in steady-state
    t_w0 = time.time()
    while time.time() - t_w0 < args.warmup:
        r, _, _ = select.select([fd], [], [], 0.1)
        if r:
            try:
                os.read(fd, 65536)
            except BlockingIOError:
                pass
    print(f"Listening on {args.port} for {args.duration:.0f}s (128-byte binary CRC16 CSI frames)...", flush=True)

    buf = bytearray()
    t_start = None
    last_print = time.time()

    csi_seqs = []
    udp_seqs = []
    rx_us_list = []
    rssis = []
    sig_modes = []
    q_drop_first = None
    q_drop_last = 0
    crc_err = 0
    resync_bytes = 0
    frames_ok = 0

    t_wait0 = time.time()
    while True:
        now = time.time()
        if t_start is None and (now - t_wait0 > 30.0):
            print("ERROR: No valid binary CSI frames received within 30s!", flush=True)
            os.close(fd)
            sys.exit(1)
        if t_start is not None and (now - t_start >= args.duration):
            break

        r, _, _ = select.select([fd], [], [], 0.2)
        if r:
            try:
                chunk = os.read(fd, 16384)
                if chunk:
                    buf.extend(chunk)
            except BlockingIOError:
                pass

        while len(buf) >= FRAME_LEN:
            if buf[0] != 0xAA or buf[1] != 0x55:
                idx = buf.find(b"\xAA\x55", 1)
                if idx == -1:
                    resync_bytes += len(buf) - 1
                    del buf[:-1]
                    break
                else:
                    resync_bytes += idx
                    del buf[:idx]
                    if len(buf) < FRAME_LEN:
                        break

            raw = bytes(buf[:FRAME_LEN])
            crc_rx = struct.unpack_from("<H", raw, FRAME_LEN - 2)[0]
            if crc16_ccitt(raw[2:FRAME_LEN - 2]) != crc_rx:
                crc_err += 1
                del buf[:2]
                continue

            del buf[:FRAME_LEN]
            vals = struct.unpack(FMT, raw)
            _, _, csi_seq, udp_seq, rx_us, rssi, sig_mode, q_drop = vals[:8]

            if t_start is None:
                t_start = time.time()
                q_drop_first = q_drop
                print(f"[SYNC] First valid frame! csi_seq={csi_seq}, udp_seq={udp_seq}, rssi={rssi} dBm, sig_mode={sig_mode}", flush=True)

            frames_ok += 1
            q_drop_last = q_drop
            csi_seqs.append(csi_seq)
            udp_seqs.append(udp_seq)
            rx_us_list.append(rx_us)
            rssis.append(rssi)
            sig_modes.append(sig_mode)

        if t_start is not None and (now - last_print >= 30.0):
            el = now - t_start
            pps = frames_ok / max(el, 1e-6)
            u_span = max(udp_seqs[-1] - udp_seqs[0] + 1, 1) if len(udp_seqs) > 1 else 1
            u_uniq = len(set(udp_seqs))
            loss_pct = 100.0 * max(0, u_span - u_uniq) / u_span
            print(
                f"  [{el:6.1f}s / {args.duration:.0f}s] frames={frames_ok} ({pps:.2f} pps) | "
                f"udp_loss={loss_pct:.2f}% | q_drop={q_drop_last - q_drop_first} | crc_err={crc_err} | rssi={np.mean(rssis[-100:]):.1f} dBm",
                flush=True,
            )
            last_print = now

    os.close(fd)
    elapsed = time.time() - t_start

    csi_arr = np.array(csi_seqs, dtype=np.int64)
    udp_arr = np.array(udp_seqs, dtype=np.int64)
    ts_arr = np.array(rx_us_list, dtype=np.int64)
    rssi_arr = np.array(rssis, dtype=np.float64)
    sig_arr = np.array(sig_modes, dtype=np.int32)

    dt_ms = np.diff(ts_arr) / 1000.0
    dt_valid = dt_ms[(dt_ms > 0.0) & (dt_ms < 10000.0)]

    csi_span = int(csi_arr[-1] - csi_arr[0] + 1)
    csi_serial_drops = max(0, csi_span - frames_ok)
    q_drops = int(q_drop_last - q_drop_first)

    # Unique non-zero UDP sequences received vs span of TX sequence numbers
    nz_udp = udp_arr[udp_arr > 0]
    if len(nz_udp) > 1:
        udp_span = int(nz_udp[-1] - nz_udp[0] + 1)
        udp_unique = int(len(np.unique(nz_udp)))
        rf_loss_pct = 100.0 * max(0, udp_span - udp_unique) / max(udp_span, 1)
    else:
        udp_span, udp_unique, rf_loss_pct = 0, 0, 0.0

    # Also compute gap-based burst statistics (>15 ms indicates >=1 missed 10 ms probe)
    n_gaps_gt15ms = int(np.sum(dt_valid > 15.0))
    n_gaps_gt50ms = int(np.sum(dt_valid > 50.0))

    summary = {
        "mode": "direct_two_board_esp32s3_softap_ht20_mcs0_binary_usb_jtag",
        "tx_port": "/dev/ttyACM0",
        "rx_port": args.port,
        "target_rate_pps": 100.0,
        "duration_s": round(elapsed, 2),
        "frames_received_pc": int(frames_ok),
        "measured_csi_pps": round(frames_ok / elapsed, 3),
        "csi_seq_span": csi_span,
        "serial_frames_missing": int(csi_serial_drops),
        "serial_delivery_pct": round(100.0 * frames_ok / max(csi_span, 1), 4),
        "rx_queue_drops": q_drops,
        "crc_errors": int(crc_err),
        "resync_bytes": int(resync_bytes),
        "udp_tx_seq_span": udp_span,
        "udp_unique_rx": udp_unique,
        "rf_packet_loss_pct": round(rf_loss_pct, 4),
        "ht20_frames_pct": round(100.0 * float(np.mean(sig_arr >= 1)), 2),
        "rssi_mean_dbm": round(float(np.mean(rssi_arr)), 2),
        "rssi_sd_dbm": round(float(np.std(rssi_arr, ddof=1)), 2),
        "dt_ms": {
            "mean": round(float(np.mean(dt_valid)), 3),
            "sd": round(float(np.std(dt_valid, ddof=1)), 3),
            "p50": round(float(np.percentile(dt_valid, 50)), 3),
            "p95": round(float(np.percentile(dt_valid, 95)), 3),
            "p99": round(float(np.percentile(dt_valid, 99)), 3),
            "max": round(float(np.max(dt_valid)), 3),
            "gaps_gt_15ms": n_gaps_gt15ms,
            "gaps_gt_50ms": n_gaps_gt50ms,
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== TWO-BOARD ESP32-S3 LINK BENCHMARK COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
