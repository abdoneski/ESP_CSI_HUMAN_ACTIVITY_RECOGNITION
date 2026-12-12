#!/usr/bin/env python3
"""
Measures real ESP32-S3 sensor-to-gateway RF & serial CSI link performance
(matching Table 3 & Fig. 10 of Armenta-Garcia et al., Sensors 2025):
  - Wi-Fi UDP probe TX (paced 10..200 pps) -> ESP32-S3 hardware wifi_csi_rx_cb
  - Exact UDP sequence gap tracking + AP BSSID CSI callback counts + queue overflow drops
  - Gateway USB-UART reception verification in RF_ONLY, ASCII (115200/921600), and BINARY (230400/921600)
"""

import os
import sys
import json
import time
import struct
import select
import termios
import socket
import argparse
import threading
import numpy as np

SERIAL_DEV = "/dev/ttyACM0"
PROBE_PORT = 3333
CTRL_PORT = 3334
PROBE_MAGIC = 0xABCD1234
OUT_JSON = "./model_out/rigorous_audit/live_link_benchmark.json"

BAUD_MAP = {
    115200: termios.B115200,
    230400: termios.B230400,
    921600: termios.B921600,
}


class SerialCollector(threading.Thread):
    def __init__(self, dev, baud, mode):
        super().__init__(daemon=True)
        self.dev = dev
        self.baud = baud
        self.mode = mode  # "RF", "ASCII", "BINARY"
        self.stop_ev = threading.Event()
        self.frames_ok = 0
        self.bytes_rx = 0
        self.crc_err = 0
        self.seq_gaps = 0
        self.timestamps = []
        self._last_seq = None
        self._fd = None

    def run(self):
        if self.mode == "RF":
            return
        self._fd = os.open(self.dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(self._fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = (termios.CS8 | termios.CREAD | termios.CLOCAL) & ~termios.HUPCL
        attrs[3] = 0
        bconst = BAUD_MAP[self.baud]
        attrs[4] = bconst
        attrs[5] = bconst
        termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
        termios.tcflush(self._fd, termios.TCIFLUSH)

        buf = bytearray()
        while not self.stop_ev.is_set():
            r, _, _ = select.select([self._fd], [], [], 0.05)
            if not r:
                continue
            try:
                chunk = os.read(self._fd, 16384)
            except OSError:
                continue
            if not chunk:
                continue
            now = time.perf_counter()
            self.bytes_rx += len(chunk)
            buf.extend(chunk)

            if self.mode == "ASCII":
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(buf[:nl]).strip()
                    del buf[:nl + 1]
                    if line.startswith(b"CSI,"):
                        parts = line.split(b",")
                        if len(parts) == 131:
                            self.frames_ok += 1
                            self.timestamps.append(now)
            elif self.mode == "BINARY":
                while len(buf) >= 145:
                    idx = buf.find(b"\xAA\x55")
                    if idx < 0:
                        del buf[:-1]
                        break
                    if idx > 0:
                        del buf[:idx]
                    if len(buf) < 145:
                        break
                    pkt = bytes(buf[:145])
                    chk = 0
                    for b in pkt[2:144]:
                        chk ^= b
                    if chk != pkt[144]:
                        self.crc_err += 1
                        del buf[:2]
                        continue
                    seq = struct.unpack_from("<I", pkt, 2)[0]
                    if self._last_seq is not None and seq > self._last_seq + 1:
                        self.seq_gaps += (seq - self._last_seq - 1)
                    self._last_seq = seq
                    self.frames_ok += 1
                    self.timestamps.append(now)
                    del buf[:145]

        # Drain trailing buffered bytes briefly
        t_end = time.time() + 0.15
        while time.time() < t_end:
            r, _, _ = select.select([self._fd], [], [], 0.02)
            if not r:
                break
            try:
                chunk = os.read(self._fd, 16384)
                if not chunk:
                    break
                self.bytes_rx += len(chunk)
                buf.extend(chunk)
            except OSError:
                break
        if self.mode == "ASCII":
            while b"\n" in buf:
                nl = buf.find(b"\n")
                line = bytes(buf[:nl]).strip()
                del buf[:nl + 1]
                if line.startswith(b"CSI,") and len(line.split(b",")) == 131:
                    self.frames_ok += 1
        elif self.mode == "BINARY":
            while len(buf) >= 145:
                idx = buf.find(b"\xAA\x55")
                if idx < 0:
                    break
                if idx > 0:
                    del buf[:idx]
                if len(buf) < 145:
                    break
                pkt = bytes(buf[:145])
                chk = 0
                for b in pkt[2:144]:
                    chk ^= b
                if chk == pkt[144]:
                    self.frames_ok += 1
                    del buf[:145]
                else:
                    del buf[:2]
        os.close(self._fd)


def ctrl_cmd(ip, cmd):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0xE0)
    sock.settimeout(2.0)
    for _ in range(3):
        sock.sendto(cmd.encode(), (ip, CTRL_PORT))
        try:
            data, _ = sock.recvfrom(1024)
            sock.close()
            return json.loads(data.decode())
        except socket.timeout:
            continue
    sock.close()
    raise RuntimeError(f"Timeout waiting for ESP32 UDP ctrl reply to '{cmd}'")


def run_trial(ip, rate_pps, duration_s, mode, baud, label="", poll_every_s=60.0):
    col = SerialCollector(SERIAL_DEV, baud, mode)
    col.start()
    time.sleep(0.05)

    ack = ctrl_cmd(ip, f"START {mode} {baud}")
    tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx_sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0xE0)
    period = 1.0 / rate_pps
    t0 = time.perf_counter()
    t_end = t0 + duration_s
    next_poll = t0 + poll_every_s
    seq = 0
    snapshots = []

    while True:
        target = t0 + seq * period
        if target >= t_end:
            break
        now = time.perf_counter()
        rem = target - now
        if rem > 0.0015:
            time.sleep(rem - 0.001)
        while time.perf_counter() < target:
            pass
        tx_us = int((time.perf_counter() - t0) * 1e6)
        pkt = struct.pack("<IIq", PROBE_MAGIC, seq, tx_us)
        tx_sock.sendto(pkt, (ip, PROBE_PORT))
        seq += 1

        if poll_every_s > 0 and time.perf_counter() >= next_poll:
            try:
                st = ctrl_cmd(ip, "STATS")
                st["tx_sent"] = seq
                st["pc_frames"] = col.frames_ok
                snapshots.append(st)
                el = st["elapsed_s"]
                print(
                    f"      [t={el:6.1f}s] tx={seq} udp_rx={st['udp_rx']} ({st['udp_rx']/max(seq,1)*100:5.2f}%) "
                    f"csi_ap={st['csi_ap']} qdrop={st['qfull_drops']} pc_rx={col.frames_ok}",
                    flush=True
                )
            except Exception:
                pass
            next_poll += poll_every_s

    tx_dur = max(time.perf_counter() - t0, 1e-6)
    tx_sock.close()
    time.sleep(0.08)
    esp_stats = ctrl_cmd(ip, "STOP")
    col.stop_ev.set()
    col.join(timeout=2.0)

    el = tx_dur
    res = {
        "label": label,
        "mode": mode,
        "baud": baud,
        "target_pps": rate_pps,
        "duration_s": duration_s,
        "tx_sent": seq,
        "tx_actual_pps": round(seq / el, 3),
        "udp_rx": esp_stats["udp_rx"],
        "udp_rx_pps": round(esp_stats["udp_rx"] / el, 3),
        "udp_loss_pct": round((1.0 - esp_stats["udp_rx"] / max(seq, 1)) * 100.0, 3),
        "udp_gaps": esp_stats["udp_gaps"],
        "udp_ooo": esp_stats["udp_ooo"],
        "udp_max_dt_ms": esp_stats["udp_max_dt_ms"],
        "csi_total": esp_stats["csi_total"],
        "csi_ap": esp_stats["csi_ap"],
        "csi_ht": esp_stats["csi_ht"],
        "csi_ap_pps": round(esp_stats["csi_ap"] / el, 3),
        "csi_invalid": esp_stats["csi_invalid"],
        "qfull_drops": esp_stats["qfull_drops"],
        "uart_frames_sent": esp_stats["uart_frames"],
        "uart_bytes_sent": esp_stats["uart_bytes"],
        "pc_frames_rx": col.frames_ok,
        "pc_rx_pps": round(col.frames_ok / el, 3),
        "pc_delivery_vs_tx_pct": round(col.frames_ok / max(seq, 1) * 100.0, 3),
        "pc_crc_err": col.crc_err,
        "pc_seq_gaps": col.seq_gaps,
        "min_heap": esp_stats["min_heap"],
        "snapshots": snapshots,
    }
    print(
        f"  [{mode:6s} {baud:6d} | {rate_pps:3d} pps x {duration_s:4.0f}s] "
        f"TX={seq} | UDP_RX={esp_stats['udp_rx']} (loss={res['udp_loss_pct']:.2f}%, max_dt={res['udp_max_dt_ms']:.1f}ms) | "
        f"CSI_AP={esp_stats['csi_ap']} ({res['csi_ap_pps']:.2f} pps, HT={esp_stats['csi_ht']}) | "
        f"QDrop={esp_stats['qfull_drops']} | PC_RX={col.frames_ok} ({res['pc_rx_pps']:.2f} pps)",
        flush=True
    )
    return res


def save_out(out):
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ip", required=True)
    p.add_argument("--mode", choices=["smoke", "hybrid"], default="hybrid")
    args = p.parse_args()

    out = {"esp32_ip": args.ip, "schedule": args.mode, "sweeps": {}}
    if args.mode == "smoke":
        out["sweeps"]["smoke"] = [
            run_trial(args.ip, 100, 5, "RF", 115200, "smoke_rf_100"),
            run_trial(args.ip, 100, 5, "ASCII", 115200, "smoke_ascii_115200_100"),
            run_trial(args.ip, 100, 5, "BINARY", 230400, "smoke_bin_230400_100"),
            run_trial(args.ip, 100, 5, "BINARY", 921600, "smoke_bin_921600_100"),
        ]
        save_out(out)
        return

    # Hybrid Schedule:
    # 1. RF_ONLY Table 3 Sweep across 20..200 pps (3 min per rate = 30 min)
    out["sweeps"]["rf_only_sweep_3min"] = []
    for r in [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]:
        out["sweeps"]["rf_only_sweep_3min"].append(run_trial(args.ip, r, 180, "RF", 115200, f"rf_{r}pps", poll_every_s=60))
        save_out(out)

    # 2. Full 20-min Endurance Run at 100 pps operating cadence (BINARY @ 921600 measures BOTH 20-min RF & Gateway end-to-end)
    out["sweeps"]["endurance_20min_100pps"] = run_trial(args.ip, 100, 1200, "BINARY", 921600, "endurance_100pps_20min", poll_every_s=60)
    save_out(out)

    # 3. Serial Throughput Curves (Fig. 10 comparison, 30s/step across full saturation range)
    out["sweeps"]["ascii_115200"] = []
    for r in [10, 20, 30, 40, 60, 80, 100]:
        out["sweeps"]["ascii_115200"].append(run_trial(args.ip, r, 30, "ASCII", 115200, f"ascii115200_{r}", poll_every_s=0))
        save_out(out)

    out["sweeps"]["ascii_921600"] = []
    for r in [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]:
        out["sweeps"]["ascii_921600"].append(run_trial(args.ip, r, 30, "ASCII", 921600, f"ascii921600_{r}", poll_every_s=0))
        save_out(out)

    out["sweeps"]["binary_230400"] = []
    for r in [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]:
        out["sweeps"]["binary_230400"].append(run_trial(args.ip, r, 30, "BINARY", 230400, f"bin230400_{r}", poll_every_s=0))
        save_out(out)

    out["sweeps"]["binary_921600"] = []
    for r in [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]:
        out["sweeps"]["binary_921600"].append(run_trial(args.ip, r, 30, "BINARY", 921600, f"bin921600_{r}", poll_every_s=0))
        save_out(out)

    print(f"\n[DONE] Saved live link benchmark -> {OUT_JSON}")


if __name__ == "__main__":
    main()
