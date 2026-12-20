# Multi-PC Agent Handoff (`PC 1: Dev/ESP32-S3` ↔ `PC 2: CachyOS AMD RX 6600`)

**Status:** `PENDING_PC2_EXECUTION`  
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
*(To be filled in by PC 2 Antigravity upon completion.)*
- **Status:** `PENDING`
- **Device:** ``
- **Total Runtime:** ``
- **Output Ledger:** `model_trainer/model_out/rigorous_audit/exp_10seed_rocm_suite.json`
- **Summary Notes:** ``
