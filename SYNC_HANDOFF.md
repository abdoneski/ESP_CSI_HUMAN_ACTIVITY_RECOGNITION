# Multi-PC Agent Handoff (`PC 1: Dev/ESP32-S3` ↔ `PC 2: CachyOS AMD RX 6600`)

**Status:** `DONE`  
**Task:** Run the pre-registered **10-seed ROCm GPU benchmark suite** for the IEEE IoT-J paper and push results back to `origin/main`.

---

## Instructions for PC 2 (Fresh CachyOS + AMD RX 6600 `gfx1032`)

### 1. Install system packages & configure Git
```bash
sudo pacman -S --needed git base-devel rocm-hip-runtime rocm-smi-lib uv
git config --global user.name "Abderrahmen Hammani"
git config --global user.email "hammabderrahmen@gmail.com"
```

### 2. Clone or pull the repo
If not yet cloned on this fresh install:
```bash
git clone https://github.com/abdoneski/ESP_CSI_HUMAN_ACTIVITY_RECOGNITION.git
cd ESP_CSI_HUMAN_ACTIVITY_RECOGNITION
```
If already cloned:
```bash
git pull origin main
```

### 3. Grant GPU (`/dev/kfd`) permissions without needing a logout
```bash
sudo usermod -aG video,render $USER
```
On a fresh install, group changes normally require logging out and back in once. To access `/dev/kfd` **immediately without rebooting or relogging**, either start a subshell via `newgrp render` or wrap GPU commands in `sg render -c "..."`.

### 4. Create Python 3.12 ROCm venv & run GPU smoke test
```bash
uv venv --python 3.12 ~/rocm_venv
source ~/rocm_venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2.4
uv pip install numpy scipy scikit-learn pywavelets

export HSA_OVERRIDE_GFX_VERSION=10.3.0
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); x=torch.randn(4,8,33,28,device='cuda'); print(torch.nn.Conv2d(8,24,3,padding=1).cuda()(x).sum())"
```
*(If `/dev/kfd` permission is denied because you have not relogged yet, wrap the python command with `sg render -c "HSA_OVERRIDE_GFX_VERSION=10.3.0 ~/rocm_venv/bin/python -c \"...\""`.)*

Verify `torch.cuda.is_available()` prints **`True`**, the device name shows the RX 6600, and the `Conv2d` sum succeeds before training.

### 5. Locate `ESP-Fi_dataset`
Because this is a fresh CachyOS install, `ESP-Fi_dataset` may live on another drive or Windows/data partition. Check:
- `./model_trainer/ESP-Fi_dataset`
- `/run/media/$USER/*`
- `/mnt/*`
- `~/`

If not found, ask the user for the exact path (or ask them to mount the Windows/data partition first). Note that `run_10seed_rocm_suite.py` automatically builds both `.npz` feature caches from `--data-dir` if they are missing.

### 6. Run the resumable 10-seed suite
Inside `model_trainer/` (replace `<PATH_TO_ESP-Fi_dataset>` with the path found in Step 5):
```bash
cd model_trainer
export HSA_OVERRIDE_GFX_VERSION=10.3.0
python run_10seed_rocm_suite.py --data-dir "<PATH_TO_ESP-Fi_dataset>" --device auto --epochs 35 --tasks baselines,channels,components,shuffle,subcarrier 2>&1 | tee run_10seed.log
```
*(If not yet relogged after `usermod`, run the command inside `sg render -c "..."`.)*

- **Pre-registered 10 seeds:** `[42, 123, 666, 777, 999, 101, 202, 303, 404, 505]`
- **Resumable:** saves incrementally after every single seed to `model_trainer/model_out/rigorous_audit/exp_10seed_rocm_suite.json`.
- If `nn.GRU` hits a MIOpen quirk on RDNA2, the script automatically retries with `torch.backends.cudnn.enabled = False`.

### 7. Return Protocol (when finished)
1. Update the **`## PC 2 Results Report`** section below with:
   - Status (`DONE`)
   - Exact device string & total runtime
   - Headline 10-seed summary numbers (`baselines`, `channels`, `components`, `shuffle`, `subcarrier`)
2. Commit and push **only** the JSON ledger and this handoff file:
```bash
git add SYNC_HANDOFF.md model_trainer/model_out/rigorous_audit/exp_10seed_rocm_suite.json
git commit -m "Complete 10-seed ROCm RX 6600 benchmark suite"
git push origin main
```
*(If HTTPS `git push` prompts for credentials, ask the user to run the push command interactively.)*

---

## PC 2 Results Report
- **Status:** `DONE`
- **Device:** `cuda:AMD Radeon Graphics (AMD Radeon RX 6600, gfx1032 w/ HSA_OVERRIDE_GFX_VERSION=10.3.0, PyTorch 2.7.1+rocm6.2.4)`
- **Total Runtime:** `~8h 18m cumulative across resumable segments (final subcarrier invocation: 10113.8s)`
- **Output Ledger:** `model_trainer/model_out/rigorous_audit/exp_10seed_rocm_suite.json`
- **Summary Notes:**
  - All 5 tasks × 10 pre-registered seeds `[42, 123, 666, 777, 999, 101, 202, 303, 404, 505]` verified complete (`epochs=35`, 0 missing seeds).
  - **Baselines (`Acc mean ± std`, F1, Fall Recall; Holm vs `Full_157K`):** `Full_157K` **87.01% ± 2.59%** (F1 86.89%, FR 96.25%), `Lite_71K` **87.10% ± 1.48%** (-0.09 pp, p_holm=0.919), `MatchedAmp_157K` 85.80% ± 1.76% (+1.21 pp, p_holm=0.120), `Pub_CNN_BiLSTM` 83.88% ± 2.64% (+3.12 pp, p_holm=0.038), `Pub_DenseNet1D_LSTM` 82.59% ± 2.88% (+4.42 pp, p_holm=0.0037), `ESPFiCNN_28K` 81.61% ± 2.95% (+5.40 pp, p_holm=0.0035).
  - **Channels (vs `Full_157K`):** `Full_SanConj` 87.19% ± 1.15% (+0.18 pp, p=0.777), `Amp_AllDop` 86.74% ± 1.47% (-0.27 pp, p=0.666), `Amp_SanPhase` 86.56% ± 2.06% (-0.45 pp, p=0.616), `Amp_RawPhase` 85.22% ± 2.63% (-1.79 pp, p=3.36e-4), `DopplerOnly` 83.04% ± 2.25% (-3.97 pp, p=6.85e-4).
  - **Components (vs `Full_157K`):** `no_stage_se` 88.30% ± 2.57% (+1.29 pp, p=0.212), `no_input_se` 86.70% ± 4.05% (-0.31 pp, p=0.832), `no_attn` 86.52% ± 2.44% (-0.49 pp, p=0.614), `no_gru` 86.03% ± 2.19% (-0.98 pp, p=0.301), `stride22_gap` 81.83% ± 3.09% (-5.18 pp, p=3.46e-3).
  - **Shuffle control:** `label_shuffle_10seed` **16.74% ± 4.81%** (F1 14.68%, FR 11.88%).
  - **Subcarrier ID (`Acc mean ± std`):** K=1 Uniform 81.70% / Var 79.11% / Learned 81.34%; K=4 Uniform 87.46% / Var 82.19% / Learned 85.89%; K=8 Uniform 87.77% / Var 83.26% / Learned 87.32%; K=16 Uniform 88.39% / Var 85.54% / Learned 87.86%.
  - **Subcarrier 4-fold LORO (`Acc mean ± std`, paired vs `VarTopK`/`UniformK`/`Full52`):** `K=52 Full52` **77.76% ± 0.65%** (FR 92.09%); `K=4` Learned **79.54% ± 0.51%** (+6.12 pp p=4.20e-10 vs Var, +1.34 pp p=8.18e-3 vs Unif, +1.77 pp p=3.66e-6 vs Full52); `K=8` Learned **79.15% ± 0.85%** (+4.88 pp p=7.83e-6 vs Var, +0.98 pp p=0.027 vs Unif, +1.38 pp p=5.38e-3 vs Full52); `K=16` Learned **79.33% ± 0.97%** (+3.58 pp p=8.40e-6 vs Var, +1.65 pp p=2.62e-3 vs Unif, +1.57 pp p=2.58e-3 vs Full52).
  - **Execution notes:** Pre-built `./cache/espfi_audited_11ch_cache.npz` before launching due to an in-process `argparse` collision in `build_audited_cache.main()`; ran Tasks 3–5 in isolated per-task processes with `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128` after one transient ROCm KFD page fault in Run 1.

---

## Phase 2 (`DONE`): `RandomK (K=4)` + 10-Seed Selector Stability

*(Your `~/rocm_venv`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, and `./cache/espfi_per_sc_stft_fp16.npy` are already set up from Phase 1!)*

### 1. Pull latest repo
```bash
git pull origin main
```

### 2. Run Phase-2 script (~15–25 min on RX 6600)
```bash
source ~/rocm_venv/bin/activate
cd model_trainer
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128
python run_pc2_randomk_and_stability.py --data-dir "<PATH_TO_ESP-Fi_dataset>" --device auto --epochs 35 --tasks random_k4,selector_stability 2>&1 | tee run_phase2.log
```
- **Resumable** per task, `K`, and seed → `model_trainer/model_out/rigorous_audit/exp_pc2_randomk_stability.json`.
- **Task A (`random_k4`):** 10-seed `RandomK (K=4)` in-domain + 4-fold LORO, paired against `LearnedGateK (K=4)` from `exp_10seed_rocm_suite.json`.
- **Task B (`selector_stability`):** 10-seed `SubcarrierSelectorNet` (`K=4, 8, 16`) ID & LORO, saving 52-bin histograms, pairwise Jaccard similarity (across seeds and across rooms), and spectral spread vs. `VarTopK`/`UniformK`.

### 3. Return Protocol (Phase 2)
Update the **`## PC 2 Phase 2 Report`** block below, then commit and push ONLY:
```bash
git add SYNC_HANDOFF.md model_trainer/model_out/rigorous_audit/exp_pc2_randomk_stability.json
git commit -m "Complete Phase-2 RandomK4 and 10-seed selector stability"
git push origin main
```

## PC 2 Phase 2 Report
- **Status:** `DONE`
- **Total Runtime:** `2h 33m 28s cumulative (9208s: random_k4 ~32m, selector_stability 7271.5s)`
- **Output Ledger:** `model_trainer/model_out/rigorous_audit/exp_pc2_randomk_stability.json`
- **Summary Notes:**
  - Verified complete across all 10 pre-registered seeds `[42, 123, 666, 777, 999, 101, 202, 303, 404, 505]` (`epochs=35`, 0 missing seeds, PyTorch `2.7.1+rocm6.2.4` on AMD RX 6600 `gfx1032` w/ `HSA_OVERRIDE_GFX_VERSION=10.3.0`).
  - **Runtime patch note:** `run_pc2_randomk_and_stability.py` line 90 (`subset_features_from_indices`) indexed axis 2 (8 channels) instead of axis 1 (52 subcarriers) of `M_f16`. Patched at runtime via a Python shim (`M_f16[:, sc_indices, :, :, :][idx_list].mean(axis=1)`) without modifying the tracked script; PC 1 should apply this fix upstream.
  - **Task A — `RandomK (K=4)` (paired vs `LearnedGateK K=4` from Phase 1):**
    - **ID:** `RandomK4` **85.31% ± 2.38%** (F1 85.27%, FR 97.50%); `LearnedGateK − RandomK4` = **+0.58 pp** (95% CI `[-1.66, +2.82]`, dz=0.185, p_t=0.572, p_wilcox=0.977).
    - **4-fold LORO:** `RandomK4` **76.36% ± 1.51%** (F1 76.41%, FR 90.97%); `LearnedGateK − RandomK4` = **+3.18 pp** (95% CI `[+2.02, +4.33]`, dz=1.968, t=6.225, p_t=1.54e-4, p_wilcox=1.95e-3).
  - **Task B — 10-Seed Selector Stability (`SubcarrierSelectorNet`, Jaccard & spectral index std):**
    - **Reference spreads (`UniformK` / global `VarTopK`):** `K=4` 19.01 / 1.12 (`[0,1,2,3]`); `K=8` 16.70 / 15.54; `K=16` 15.72 / 14.63.
    - **ID (`J_seeds`, within-trial spread, modal `top_k`):** `K=4` **0.3807**, spread **11.881**, `[0, 51, 1, 2]`; `K=8` **0.3854**, spread **13.904**, `[0, 1, 51, 50, 49, 2, 48, 25]`; `K=16` **0.3962**, spread **13.932**, `[0, 1, 51, 2, 49, 50, 48, 47, 46, 45, 4, 3, 25, 26, 44, 5]`.
    - **4-fold LORO (`J_rooms mean ± std`, within-trial spread):** `K=4` **0.3341 ± 0.1137**, spread **12.321**; `K=8` **0.2878 ± 0.0779**, spread **14.035**; `K=16` **0.2538 ± 0.0381**, spread **14.034**.
