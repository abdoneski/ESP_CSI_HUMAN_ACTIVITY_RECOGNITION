# Full-Band Complex Wi-Fi CSI Activity Recognition via Framework-Free PIE SIMD Kernels on ESP32-S3

Official code, bare-metal/framework-free ESP-IDF C kernels, and audited JSON benchmarks for **ARC'26** (Submission `ARC26-P038`, Track: *Robotics & Autonomous Systems*, Poster Presentation).

## Key Verified Results (`ESP-Fi HAR`: 4 Rooms, 8 Subjects, 7 Active Classes)

| Metric / Benchmark | Verified Result | Notes |
|---|---|---|
| **5-Seed In-Domain Accuracy (`Full 157K`)** | **88.75% ± 1.65%** | **+3.21 pp** vs. capacity-matched amplitude (`85.54% ± 2.46%`, Holm paired-$t$ $p_{\text{Holm}}=0.0303$); **97.50%** Fall Recall |
| **Out-of-Distribution Generalization** | `80.54%` LOSO / `76.21%` LORO | Parity with matched amplitude (`81.16%` LOSO, `78.12%` LORO); zero-label AdaBN lifts LORO `77.63% → 78.66%` (`+1.03 pp`) |
| **$K=1$ vs. $K=52$ Subcarrier Collapse** | `65.09%` / `72.95%` / `77.50%` | Static & dynamic $K=1$ pruning trails $K=52$ by `-11.25` to `-23.66 pp` across multi-room splits |
| **Polar 100 Hz Loss & Rate Recovery** | `87.65%` acc, **100% FR** `[89.3,100%]` | Evaluated on Seed 666 (`87.50%` clean polar) at 20% Bernoulli packet loss and across 80–120 Hz drift |
| **ESP32-S3 PIE SIMD Inference (`Full 157K`)** | **177.36 ms** (**9.7×** vs. `-O3`) | `43.04M` MACs (`1.01 MACs/cyc`), `179.34 KB` measured footprint (`60.0 KB` free DRAM, `7.48 MB` free PSRAM) |
| **On-Chip 8-Ch DSP (Paired-Real 64-pt FFT)** | **695.85 ms** (`873.21 ms` compute) | Total decision latency `~10.4 s` (`9.5 s` acquisition + `0.873 s` compute); `Lite 71K` runs in `92.27 ms` (`788.12 ms` E2E) |
| **On-Chip Silicon Parity (224/224 C3 Replay)** | **100% FP32 / 99.55% INT8** | Seed 666 (`91.07%` / `91.52%`) on physical `ESP32-S3 rev v0.2`; **99.20%** 5-seed INT8 parity in bit-exact host C |
| **Live Two-Board ESP32-S3 SoftAP Link** | **0.48% RF loss, 0 serial drops** | `67,026` continuous frames at `100.0 pps`, `2.30 ms` jitter SD |

## Repository Structure

```text
├── README.md
├── .gitignore
└── model_trainer/
    ├── build_audited_cache.py              # 8-channel complex I/Q STFT + polar 100 Hz resampling
    ├── run_rigorous_benchmarks.py          # Leakage-free 5-seed, 8-fold LOSO, 4-fold LORO, Stage 1-4 controls
    ├── eval_protocol_completeness_holm.py  # Holm-Bonferroni family tests + re-implemented CNN-BiLSTM / DenseNet1D-LSTM
    ├── eval_shortcut_and_shuffle.py        # Metadata timing-only & label-shuffle negative controls
    ├── eval_packet_loss_robustness.py      # Bernoulli & burst packet-loss robustness
    ├── eval_t2_int8_5seeds_and_robustness.py # 5-seed C INT8 parity, jitter, rate-mismatch, window-shift tests
    ├── eval_quantization_dissection.py     # Layer-by-layer CNN vs. BiGRU vs. Attention W8A8/W4A8 sensitivity
    ├── run_1subcarrier_experiment.py       # K=1 static/dynamic subcarrier vs. K=52 ablation
    ├── run_prewriting_audit_pack.py        # 5-seed ablations, prior-shift Fall PPV, reproducibility hashes
    ├── run_onchip_224_esp32s3.py           # Host streamer for 224/224 silicon parity on ESP32-S3
    ├── run_twoboard_s3_link_bench.py       # Live two-board ESP32-S3 SoftAP link logger
    ├── esp32_s3_opt_bench/                 # Framework-free 128-bit Xtensa PIE SIMD + paired-real FFT C kernels
    ├── esp32_s3_onchip_eval/               # Full 224-trial ESP32-S3 INT8/FP32 verification firmware
    ├── esp32_s3_twoboard_tx/               # Direct ESP32-S3 SoftAP HT20 MCS0 CSI transmitter
    ├── esp32_s3_twoboard_rx/               # Direct ESP32-S3 binary CRC-16 receiver
    └── model_out/rigorous_audit/*.json     # Complete verified JSON experimental ledgers
```

## Quickstart & Reproduction

### 1. Python Pipeline & Dataset Verification
1. Download the public **ESP-Fi HAR** dataset (Wen *et al.*, *Ad Hoc Networks* 2026, `10.1016/j.adhoc.2026.104192`) into `model_trainer/ESP-Fi_dataset/`.
2. Extract audited caches and run the deterministic benchmarks (`seeds = [42, 123, 666, 777, 999]`):
```bash
cd model_trainer
python3 build_audited_cache.py
python3 run_rigorous_benchmarks.py --stage all
python3 eval_protocol_completeness_holm.py
python3 eval_quantization_dissection.py
python3 run_1subcarrier_experiment.py
```

### 2. Flash ESP32-S3 PIE SIMD & On-Chip DSP Benchmark (`ESP-IDF v6.1-dev`)
```bash
cd model_trainer/esp32_s3_opt_bench
idf.py set-target esp32s3
idf.py build flash monitor
```

### 3. Live Two-Board ESP32-S3 SoftAP CSI Link
Flash `model_trainer/esp32_s3_twoboard_tx` onto the TX board and `model_trainer/esp32_s3_twoboard_rx` onto the RX board (`921,600`/USB-Serial-JTAG binary CRC-16 frames), then log link telemetry with:
```bash
cd model_trainer
python3 run_twoboard_s3_link_bench.py
```

## Audited Results & Honest Limitations
All metrics in `model_trainer/model_out/rigorous_audit/master_verified_results.json` come directly from physical runs. Note key deployment boundaries: `ESP-Fi HAR` contains 7 active classes with no empty/idle class (single-window Fall PPV drops to `8.6%` at $\pi=10^{-4}$ without an energy gate), silicon classification parity replays C3-recorded `ESP-Fi` traces rather than live S3 human IRB trials, and active hardware power (`mW`/`mJ`) was not measured.
