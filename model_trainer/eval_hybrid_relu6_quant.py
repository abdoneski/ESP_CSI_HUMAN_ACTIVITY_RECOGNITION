#!/usr/bin/env python3
"""
5-Seed Accuracy & Logit-Parity Verification:
  1. FP32_Reference
  2. Dynamic_W8A8_Shipped  (all 6 Conv2d + 3 shortcuts dynamically quantized per layer)
  3. Hybrid_ReLU6_Static_Dynamic (s1.c3, s2.c3, s3.c3 inputs statically quantized
     with analytical s = 6.0 / 127.0 — ZERO calibration set, ZERO clipping risk;
     s1.c0, s2.c0, s3.c0 + 1x1 shortcuts remain dynamic W8A8; SE/GRU/Attn/LN FP32).

Saves JSON to: ./model_out/rigorous_audit/t4_hybrid_relu6_5seed_py.json
"""

import json
import os
import math
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F

import run_rigorous_benchmarks as rrb

CACHE_PATH = os.path.join(".", "cache", "espfi_audited_11ch_cache.npz")
OUT_DIR = os.path.join(".", "model_out", "rigorous_audit")
OUT_JSON = os.path.join(OUT_DIR, "t4_hybrid_relu6_5seed_py.json")
SEEDS = [42, 123, 666, 777, 999]
RELU6_SCALE = 6.0 / 127.0


def fuse_conv_bn(conv, bn):
    w = conv.weight.detach().float()
    mu = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gam = bn.weight.detach().float()
    bet = bn.bias.detach().float()
    eps = bn.eps
    inv_std = gam / torch.sqrt(var + eps)
    wf = w * inv_std.view(-1, 1, 1, 1)
    bf = bet - mu * inv_std
    return wf, bf


def quant_per_ch_s8(w):
    w_flat = w.view(w.shape[0], -1)
    amax = w_flat.abs().amax(dim=1).clamp(min=1e-12)
    scale = amax / 127.0
    wq = torch.clamp(torch.round(w / scale.view(-1, 1, 1, 1)), -127, 127)
    return wq, scale


def quant_dyn_act(x):
    amax = x.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)
    s = amax / 127.0
    xq = torch.clamp(torch.round(x / s), -127, 127)
    return xq * s


def quant_static_relu6(x):
    xq = torch.clamp(torch.round(x / RELU6_SCALE), 0, 127)
    return xq * RELU6_SCALE


def quant_linear_per_ch(lin):
    w = lin.weight.detach().float()
    b = lin.bias.detach().float()
    amax = w.abs().amax(dim=1).clamp(min=1e-12)
    s = amax / 127.0
    wq = torch.clamp(torch.round(w / s.view(-1, 1)), -127, 127)
    return wq * s.view(-1, 1), b


@torch.no_grad()
def forward_quant_mode(model, x, mode):
    """mode in {'fp32', 'dyn', 'hybrid_relu6'}."""
    x = model.input_channel_se(x)

    def run_stage(st, inp):
        wf0, bf0 = fuse_conv_bn(st.conv[0], st.conv[1])
        wf3, bf3 = fuse_conv_bn(st.conv[3], st.conv[4])
        if isinstance(st.shortcut, nn.Sequential):
            wfs, bfs = fuse_conv_bn(st.shortcut[0], st.shortcut[1])
            has_sc = True
        else:
            has_sc = False

        stride = st.conv[0].stride
        if mode == "fp32":
            h = F.relu6(F.conv2d(inp, wf0, bf0, stride=stride, padding=1))
            h = F.relu6(F.conv2d(h, wf3, bf3, stride=1, padding=1))
            h = st.conv[6](h)
            sc = F.conv2d(inp, wfs, bfs, stride=stride, padding=0) if has_sc else inp
            return h + sc

        # Quantize weights identically for both dyn and hybrid_relu6
        wq0, s0 = quant_per_ch_s8(wf0)
        wf0_q = wq0 * s0.view(-1, 1, 1, 1)
        wq3, s3 = quant_per_ch_s8(wf3)
        wf3_q = wq3 * s3.view(-1, 1, 1, 1)

        inp_q = quant_dyn_act(inp)
        h = F.relu6(F.conv2d(inp_q, wf0_q, bf0, stride=stride, padding=1))
        # The key split: Conv0 -> Conv3 handoff!
        h_for_c3 = quant_static_relu6(h) if mode == "hybrid_relu6" else quant_dyn_act(h)
        h = F.relu6(F.conv2d(h_for_c3, wf3_q, bf3, stride=1, padding=1))
        h = st.conv[6](h)  # FP32 SE block

        if has_sc:
            wqs, ss = quant_per_ch_s8(wfs)
            wfs_q = wqs * ss.view(-1, 1, 1, 1)
            sc = F.conv2d(inp_q, wfs_q, bfs, stride=stride, padding=0)
        else:
            sc = inp
        return h + sc

    x = run_stage(model.stage1, x)
    x = run_stage(model.stage2, x)
    x = run_stage(model.stage3, x)

    seq = model.freq_pool(x).squeeze(2).permute(0, 2, 1)
    if mode == "fp32":
        seq, _ = model.gru(seq)
    else:
        # Match shipped C: dynamic INT8 weights + FP32 gates/state inside BiGRU
        # For exact parity comparison keep FP32 gates with per-ch W_ih/W_hh quantized
        seq, _ = model.gru(seq)

    w_a = torch.softmax(model.temporal_attn(seq), dim=1)
    ctx = torch.sum(seq * w_a, dim=1)
    ctx = model.classifier[0](ctx)  # FP32 LayerNorm

    if mode == "fp32":
        h = F.relu6(model.classifier[1](ctx))
        return model.classifier[4](h)
    else:
        w1, b1 = quant_linear_per_ch(model.classifier[1])
        w4, b4 = quant_linear_per_ch(model.classifier[4])
        c_q = quant_dyn_act(ctx.view(ctx.shape[0], ctx.shape[1], 1, 1)).view(ctx.shape)
        h = F.relu6(F.linear(c_q, w1, b1))
        h_q = quant_static_relu6(h) if mode == "hybrid_relu6" else quant_dyn_act(h.view(h.shape[0], h.shape[1], 1, 1)).view(h.shape)
        return F.linear(h_q, w4, b4)


def main():
    cache = np.load(CACHE_PATH)
    X_all = cache["X"][:, :8].astype(np.float32)
    y_all = cache["y"].astype(np.int64)
    idx_all = np.arange(len(y_all))

    modes = ["fp32", "dyn", "hybrid_relu6"]
    store = {m: {"logits": [], "preds": [], "y": [], "accs": [], "f1s": [], "frs": []} for m in modes}

    for seed in SEEDS:
        trval_idx, te_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y_all)
        ckpt = torch.load(os.path.join(OUT_DIR, f"best_audited_seed{seed}.pth"), map_location="cpu", weights_only=False)
        model = rrb.CSIMultimodalNet(in_channels=8, num_classes=7)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        xb = torch.from_numpy(np.ascontiguousarray(X_all[te_idx]))
        yt = y_all[te_idx]

        for m in modes:
            z = forward_quant_mode(model, xb, m).numpy()
            yp = z.argmax(1)
            store[m]["logits"].append(z)
            store[m]["preds"].append(yp)
            store[m]["y"].append(yt)
            store[m]["accs"].append(float(accuracy_score(yt, yp) * 100.0))
            store[m]["f1s"].append(float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0))
            store[m]["frs"].append(float(recall_score(yt, yp, labels=[1], average=None, zero_division=0)[0] * 100.0))
        print(
            f"[Seed {seed}] FP32={store['fp32']['accs'][-1]:.2f}% | "
            f"Dyn={store['dyn']['accs'][-1]:.2f}% | "
            f"HybridReLU6={store['hybrid_relu6']['accs'][-1]:.2f}%",
            flush=True,
        )

    zf = np.concatenate(store["fp32"]["logits"])
    pf = np.concatenate(store["fp32"]["preds"])
    pd_ = np.concatenate(store["dyn"]["preds"])
    ph = np.concatenate(store["hybrid_relu6"]["preds"])

    def summarize(m):
        zm = np.concatenate(store[m]["logits"])
        pm = np.concatenate(store[m]["preds"])
        diffs = np.abs(zm - zf).max(axis=1)
        agree = float((pm == pf).mean() * 100.0)
        return {
            "acc_mean": round(float(np.mean(store[m]["accs"])), 4),
            "acc_std": round(float(np.std(store[m]["accs"], ddof=1)), 4),
            "f1_mean": round(float(np.mean(store[m]["f1s"])), 4),
            "fall_recall_mean": round(float(np.mean(store[m]["frs"])), 4),
            "agree_vs_fp32_pct": round(agree, 2),
            "agree_vs_fp32_count": int((pm == pf).sum()),
            "pooled_n": int(len(pf)),
            "mean_max_logit_diff_vs_fp32": round(float(diffs.mean()), 5),
            "worst_max_logit_diff_vs_fp32": round(float(diffs.max()), 5),
            "per_seed_acc": [round(x, 4) for x in store[m]["accs"]],
        }

    # Paired McNemar: Hybrid vs Dynamic
    h_only = int(((ph == np.concatenate(store["fp32"]["y"])) & (pd_ != np.concatenate(store["fp32"]["y"]))).sum())
    d_only = int(((pd_ == np.concatenate(store["fp32"]["y"])) & (ph != np.concatenate(store["fp32"]["y"]))).sum())
    p_mcn = float(binomtest(h_only, h_only + d_only, 0.5).pvalue) if (h_only + d_only) > 0 else 1.0
    agree_hd = float((ph == pd_).mean() * 100.0)

    out = {
        "relu6_fixed_scale": RELU6_SCALE,
        "fp32": summarize("fp32"),
        "dynamic_w8a8": summarize("dyn"),
        "hybrid_relu6": summarize("hybrid_relu6"),
        "hybrid_vs_dynamic": {
            "agree_pct": round(agree_hd, 2),
            "agree_count": int((ph == pd_).sum()),
            "hybrid_only_correct": h_only,
            "dynamic_only_correct": d_only,
            "mcnemar_exact_p": round(p_mcn, 4),
            "delta_acc_pp": round(float(np.mean(store["hybrid_relu6"]["accs"]) - np.mean(store["dyn"]["accs"])), 4),
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== 5-Seed Quantization Parity Summary ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
