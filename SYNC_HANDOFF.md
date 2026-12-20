# Multi-PC Agent Handoff (`PC 1: Dev/ESP32-S3` ↔ `PC 2: CachyOS AMD RX 6600`)

**Status:** `PENDING_PC2_EXECUTION`  
**Task:** Run the pre-registered **10-seed ROCm GPU benchmark suite** for the IEEE IoT-J paper and push results back to `origin/main`.

---

## Instructions for PC 2 (CachyOS + AMD RX 6600 `gfx1032`)

### 1. Pull latest repo
```bash
git pull origin main
```

### 2. Set up ROCm PyTorch (once)
```bash
sudo pacman -S --needed rocm-hip-runtime rocm-smi-lib uv
sudo usermod -aG video,render $USER
# Log out & back in once if you weren't already in video/render

uv venv --python 3.12 ~/rocm_venv
source ~/rocm_venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2.4
uv pip install numpy scipy scikit-learn pywavelets

export HSA_OVERRIDE_GFX_VERSION=10.3.0
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); x=torch.randn(4,8,33,28,device='cuda'); print(torch.nn.Conv2d(8,24,3,padding=1).cuda()(x).sum())"
```
Verify `torch.cuda.is_available()` prints **`True`** and the RX 6600 device name before training.

### 3. Run the resumable 10-seed suite
Inside `model_trainer/` (adjust `--data-dir` if `ESP-Fi_dataset` lives elsewhere, e.g., `../data`):
```bash
cd model_trainer
export HSA_OVERRIDE_GFX_VERSION=10.3.0
python run_10seed_rocm_suite.py --data-dir ./ESP-Fi_dataset --device auto --epochs 35 --tasks baselines,channels,components,shuffle,subcarrier
```
- **Pre-registered 10 seeds:** `[42, 123, 666, 777, 999, 101, 202, 303, 404, 505]`
- **Resumable:** saves incrementally after every single seed to `model_trainer/model_out/rigorous_audit/exp_10seed_rocm_suite.json`.
- If `nn.GRU` hits a MIOpen quirk on RDNA2, the script automatically retries with `torch.backends.cudnn.enabled = False`.

### 4. Return Protocol (when finished)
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

---

## PC 2 Results Report
*(To be filled in by PC 2 Antigravity upon completion.)*
- **Status:** `PENDING`
- **Device:** ``
- **Total Runtime:** ``
- **Output Ledger:** `model_trainer/model_out/rigorous_audit/exp_10seed_rocm_suite.json`
- **Summary Notes:** ``
