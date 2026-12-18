# Full-Band Complex Wi-Fi CSI Activity Recognition via Framework-Free PIE SIMD Kernels on ESP32-S3

Official Python training/audit suite, framework-free ESP-IDF C inference & DSP kernels, ESP32-S3 firmware projects, audited `.pth` checkpoints, and verified JSON benchmarks.

## Key Verified Results (`ESP-Fi HAR`: 4 Rooms, 8 Subjects, 7 Active Classes)

| Metric / Benchmark | Verified Result | Notes |
|---|---|---|
| **5-Seed In-Domain Accuracy (`Full 157K`)** | **88.75% ± 1.65%** | **+3.21 pp** vs. capacity-matched amplitude (`85.54% ± 2.46%`, Holm paired-$t$ $p_{\text{Holm}}=0.0303$); **97.50%** Fall Recall |
| **Out-of-Distribution Generalization** | `80.54%` LOSO / `76.21%` LORO | Parity with matched amplitude (`81.16%` LOSO, `78.12%` LORO); zero-label AdaBN lifts LORO `77.63% → 78.66%` (`+1.03 pp`) |
| **$K=1$ vs. $K=52$ Subcarrier Collapse** | `65.09%` / `72.95%` / `77.50%` | Static & dynamic $K=1$ pruning trails $K=52$ by `-11.25` to `-23.66 pp` across multi-room splits |
| **Polar 100 Hz Loss & Rate Recovery** | `87.65%` acc, **100% FR** `[89.3,100%]` | Evaluated on Seed 666 (`87.50%` clean polar) at 20% Bernoulli packet loss and across 80–120 Hz drift |
| **ESP32-S3 PIE SIMD Inference (`Full 157K`)** | **177.36 ms** (**9.7×** vs. `-O3`) | `43.04M` MACs (`1.01 MACs/cyc`), `179.34 KB` measured footprint (`60.0 KB` free DRAM, `7.48 MB` free PSRAM) |
| **Batch On-Chip 8-Ch DSP (64-pt FFT)** | **695.85 ms** (`873.21 ms` compute) | Total decision latency `~10.4 s` (`9.5 s` acquisition + `0.873 s` compute); `Lite 71K` runs in `92.27 ms` (`788.12 ms` E2E) |
| **Incremental Ring-Buffer 8-Ch DSP (`hop=32`)** | **76.92 ms** (**8.83×** vs. batch) | `254.21 ms` full streaming compute (`76.92 + 177.29 ms`, `< 320 ms` hop); `166.89 ms` (`Lite 71K`); `argmax` parity verified |
| **On-Chip Silicon Parity (224/224 C3 Replay)** | **100% FP32 / 99.55% INT8** | Seed 666 (`91.07%` / `91.52%`) on physical `ESP32-S3 rev v0.2`; **99.20%** 5-seed INT8 parity in bit-exact host C |
| **Live Two-Board ESP32-S3 SoftAP Link** | **0.48% RF loss, 0 serial drops** | `67,026` continuous frames at `100.0 pps`, `2.30 ms` jitter SD |

## Repository Structure

```text
├── README.md
├── requirements.txt
├── .gitignore
├── firmware/                                       # All 8 ESP-IDF ESP32-S3 firmware projects
│   ├── esp32-csi-project-collector/                # Standalone ESP32-S3 Wi-Fi CSI collector + PC CSV logger
│   ├── esp32_s3_opt_bench/                         # Framework-free 128-bit Xtensa PIE SIMD + paired-real FFT benchmark
│   ├── esp32_s3_ring_bench/                        # Incremental ring-buffer STFT (8.83× DSP speedup) benchmark
│   ├── esp32_s3_live_infer/                        # Dual-core Wi-Fi STA + PSRAM ring buffer + real-time INT8 inference
│   ├── esp32_s3_onchip_eval/                       # Full 224-trial ESP32-S3 INT8/FP32 verification firmware
│   ├── esp32_s3_twoboard_tx/                       # Direct ESP32-S3 SoftAP HT20 MCS0 CSI transmitter
│   ├── esp32_s3_twoboard_rx/                       # Direct ESP32-S3 binary CRC-16 receiver
│   └── esp32_s3_link_bench/                        # Binary CRC-16 vs. ASCII serial transport benchmark
└── model_trainer/
    ├── build_audited_cache.py                      # 8-channel complex I/Q STFT + polar 100 Hz resampling
    ├── run_rigorous_benchmarks.py                  # Leakage-free 5-seed, 8-fold LOSO, 4-fold LORO, Stage 1-4 controls
    ├── run_subcarrier_pareto_and_learned.py        # K in {1,4,8,16,26,52} Pareto + SubcarrierSelectorNet (AMD/CUDA/CPU)
    ├── eval_protocol_completeness_holm.py          # Holm-Bonferroni family tests + re-implemented baselines
    ├── eval_shortcut_and_shuffle.py                # Metadata timing-only & label-shuffle negative controls
    ├── eval_packet_loss_robustness.py              # Bernoulli & burst packet-loss robustness
    ├── eval_t2_int8_5seeds_and_robustness.py       # 5-seed C INT8 parity, jitter, rate-mismatch, window-shift tests
    ├── eval_quantization_dissection.py             # Layer-by-layer CNN vs. BiGRU vs. Attention W8A8/W4A8 sensitivity
    ├── run_1subcarrier_experiment.py               # K=1 static/dynamic subcarrier vs. K=52 ablation
    ├── run_prewriting_audit_pack.py                # 5-seed ablations, prior-shift Fall PPV, reproducibility hashes
    ├── run_onchip_224_esp32s3.py                   # Host streamer for 224/224 silicon parity on ESP32-S3
    ├── run_twoboard_s3_link_bench.py               # Live two-board ESP32-S3 SoftAP link logger
    ├── measure_sensor_to_gateway_link.py           # Host tester for Binary CRC-16 vs. ASCII UART throughput
    └── model_out/rigorous_audit/
        ├── best_audited_seed{42,123,666,777,999}.pth  # Audited 5-seed FP32 checkpoints (649 KB each)
        ├── best_polar_seed666.pth                  # Audited polar-resampled Seed-666 checkpoint
        └── *.json                                  # Complete verified JSON experimental ledgers
```

---

## ESP32-S3 Hardware & Flashing Guide

### Prerequisites
- **Hardware:** `ESP32-S3` module with **8 MB Octal PSRAM** (tested on `ESP32-S3 QFN56 rev v0.2` at `240 MHz`, `2 × ESP32-S3` boards required for the live SoftAP TX/RX link).
- **Toolchain:** `ESP-IDF v6.1-dev` (export the environment in every new shell before running `idf.py`):
  ```bash
  source ~/esp/esp-idf/export.sh   # or activate your Espressif EIM shell on Linux/Windows
  ```
- **Serial Ports (Linux):** Native USB-Serial-JTAG enumerates as `/dev/ttyACM0` (and `/dev/ttyACM1` when two boards are connected). Ensure dialout/uucp permissions and verify ports with `ls -l /dev/ttyACM* /dev/ttyUSB*`.

### Firmware Projects Overview

| Firmware Folder | Boards | Wi-Fi Credentials Needed? | Purpose & Verified Result |
|---|---|---|---|
| `firmware/esp32_s3_opt_bench` | 1× ESP32-S3 | No | Benchmarks `-O3` PIE SIMD INT8 (`177.36 ms`, `9.7×`), batch paired-real FFT DSP (`695.85 ms`), and `0.000000` scalar parity |
| `firmware/esp32_s3_ring_bench` | 1× ESP32-S3 | No | Incremental ring-buffer STFT (`76.92 ms` DSP = `8.83×` speedup, `254.21 ms` full streaming compute, `argmax` parity) |
| `firmware/esp32_s3_live_infer` | 1× ESP32-S3 | Connects to `esp32_s3_twoboard_tx` | Dual-core live STA RX + PSRAM 950-frame ring buffer + motion-energy gate + PIE SIMD INT8 inference |
| `firmware/esp32_s3_onchip_eval` | 1× ESP32-S3 | No | Streams and scores all `224/224` C3 Seed-666 trials on silicon (`100%` FP32 / `99.55%` INT8 parity) |
| `firmware/esp32_s3_twoboard_tx` + `rx` | 2× ESP32-S3 | No (built-in SoftAP) | Direct `20 MHz` HT20 MCS0 link (`67,026` frames, `0.48%` RF loss, `100.0 pps`, `0` serial drops) |
| `firmware/esp32_s3_link_bench` | 1× ESP32-S3 | Yes (`main/main.c`) | Compares binary CRC-16 (`198.9 pps`) vs. legacy ASCII UART (`32.5 pps`) gateway transport |
| `firmware/esp32-csi-project-collector` | 1× ESP32-S3 | Yes (`main/wifi.h`) | Standalone raw CSI capture firmware paired with `pc/csi_collector.py` |

### 1. Build & Flash Benchmarks (`opt_bench` & `ring_bench`)
```bash
cd firmware/esp32_s3_ring_bench   # or firmware/esp32_s3_opt_bench
idf.py set-target esp32s3
idf.py -p /dev/ttyACM0 build flash monitor
```
*(Press `Ctrl+]` to exit `idf.py monitor` before running any Python serial script on the same port.)*

### 2. Flash & Run 224-Trial On-Chip Silicon Parity (`FP32` & `INT8`)
1. Flash `firmware/esp32_s3_onchip_eval`:
   ```bash
   cd firmware/esp32_s3_onchip_eval
   idf.py set-target esp32s3
   idf.py -p /dev/ttyACM0 build flash
   ```
2. Stream all 224 Seed-666 test trials from the host cache (`model_trainer/run_onchip_224_esp32s3.py` expects `/dev/ttyACM0`):
   ```bash
   cd ../../model_trainer
   python3 run_onchip_224_esp32s3.py
   ```

### 3. Flash & Run the Live Two-Board ESP32-S3 SoftAP Link / Live Inference
1. Flash **TX** onto Board 1 (`/dev/ttyACM0`):
   ```bash
   cd firmware/esp32_s3_twoboard_tx
   idf.py set-target esp32s3
   idf.py -p /dev/ttyACM0 build flash
   ```
2. Flash **RX** (`esp32_s3_twoboard_rx` for binary logging, or `esp32_s3_live_infer` for standalone dual-core inference) onto Board 2 (`/dev/ttyACM1`):
   ```bash
   cd ../esp32_s3_twoboard_rx   # or ../esp32_s3_live_infer
   idf.py set-target esp32s3
   idf.py -p /dev/ttyACM1 build flash
   ```
3. For binary logging (`twoboard_rx`), record on the host (use `--duration 1200` for the 20-minute endurance run):
   ```bash
   cd ../../model_trainer
   python3 run_twoboard_s3_link_bench.py --port /dev/ttyACM1 --duration 1200
   ```

---

## Python Training & Subcarrier Sweep Reproduction (Linux / Windows AMD GPU)

1. Clone this repository (includes the audited `.pth` checkpoints and JSON ledgers) and place the public **ESP-Fi HAR** dataset (Wen *et al.*, *Ad Hoc Networks* 2026, `10.1016/j.adhoc.2026.104192`) at `model_trainer/ESP-Fi_dataset/`.
2. Install Python dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1    # Linux: source .venv/bin/activate
   pip install -r requirements.txt
   pip install torch-directml        # Windows AMD Radeon GPU only
   ```
3. Run the intermediate subcarrier Pareto & `SubcarrierSelectorNet` sweep (`K in {1, 4, 8, 16, 26, 52}`; auto-builds the per-subcarrier STFT cache on first run):
   ```powershell
   cd model_trainer
   python run_subcarrier_pareto_and_learned.py --device auto --mode both
   ```
4. Reproduce the core leakage-free audit suite (`seeds = [42, 123, 666, 777, 999]`):
   ```bash
   cd model_trainer
   python build_audited_cache.py
   python run_rigorous_benchmarks.py --stage all
   python eval_protocol_completeness_holm.py
   python eval_quantization_dissection.py
   python run_1subcarrier_experiment.py
   ```

## Audited Results & Honest Limitations
All metrics in `model_trainer/model_out/rigorous_audit/master_verified_results.json` and `t3_esp32s3_ring_bench.json` come directly from physical runs. Note key deployment boundaries: `ESP-Fi HAR` contains 7 active classes with no empty/idle class (single-window Fall PPV drops to `8.6%` at $\pi=10^{-4}$ without an energy gate), silicon classification parity replays C3-recorded `ESP-Fi` traces rather than live S3 human IRB trials, and active hardware power (`mW`/`mJ`) was not measured.
