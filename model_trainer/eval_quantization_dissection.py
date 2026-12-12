#!/usr/bin/env python3
"""
Layer-by-Layer Quantization Sensitivity Dissection (CNN vs. BiGRU vs. Attention)
Across all 5 audited seeds [42, 123, 666, 777, 999] (n = 1,120 test trials).

Answers:
  1. Why does our ESP32-S3 INT8 PIE SIMD model resist quantization so well (99.20% parity)?
  2. What is the exact quantization error contributed by CNN vs. BiGRU vs. Attention?
  3. What happens when we also quantize Attention, SE, GRU gates/states, use naive
     per-tensor/static scales (TFLite Micro style), or push down to 4-bit (W4A8)?
"""

import os
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score

import run_rigorous_benchmarks as rrb

OUT_DIR = "./model_out/rigorous_audit"
OUT_JSON = os.path.join(OUT_DIR, "quantization_sensitivity_dissection.json")
SEEDS = [42, 123, 666, 777, 999]


def q_symm_per_channel(w, bits=8):
    """Symmetric per-output-channel fake quantization."""
    qmax = (1 << (bits - 1)) - 1
    dims = tuple(range(1, w.ndim))
    amax = w.abs().amax(dim=dims, keepdim=True).clamp(min=1e-12)
    scale = amax / qmax
    return (w / scale).round().clamp(-qmax, qmax) * scale


def q_symm_per_tensor(x, bits=8, fixed_amax=None):
    """Symmetric per-tensor fake quantization (dynamic if fixed_amax is None, else static)."""
    qmax = (1 << (bits - 1)) - 1
    if fixed_amax is None:
        # Dynamic per-sample amax (matching quantize_symm_int8_opt on ESP32-S3!)
        dims = tuple(range(1, x.ndim))
        amax = x.abs().amax(dim=dims, keepdim=True).clamp(min=1e-12)
    else:
        amax = torch.tensor(max(float(fixed_amax), 1e-12), dtype=x.dtype, device=x.device)
    scale = amax / qmax
    return (x / scale).round().clamp(-qmax, qmax) * scale


def fuse_conv_bn(conv, bn):
    """Exact Conv2d + BatchNorm2d folding (matching our C export)."""
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels)
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    inv_sd = gamma / torch.sqrt(var + bn.eps)
    w_f = w * inv_sd.view(-1, 1, 1, 1)
    b_f = (b - mean) * inv_sd + beta
    return w_f, b_f


def forward_dissected(model, x, cfg, static_scales=None):
    """
    Runs CSIMultimodalNet with independent quantization switches for:
      - cnn_bits, cnn_act_bits, cnn_pertensor
      - se_bits
      - gru_bits, gru_act_bits, gru_quant_gates_state, gru_pertensor
      - attn_bits, attn_quant_softmax
      - cls_bits
    """
    def qw(w, bits, pertensor=False):
        if bits is None:
            return w
        return q_symm_per_tensor(w.unsqueeze(0), bits).squeeze(0) if pertensor else q_symm_per_channel(w, bits)

    def qa(a, bits, key=None):
        if bits is None:
            return a
        famax = static_scales.get(key) if (static_scales is not None and key in static_scales) else None
        return q_symm_per_tensor(a, bits, fixed_amax=famax)

    def run_se(feat, se_mod, tag):
        z = feat.mean(dim=(2, 3))
        w1, b1 = se_mod.fc[2].weight.detach(), se_mod.fc[2].bias.detach()
        w2, b2 = se_mod.fc[4].weight.detach(), se_mod.fc[4].bias.detach()
        if cfg.get("se_bits"):
            z_q = qa(z, cfg["se_bits"], f"{tag}_z")
            h = F.relu6(F.linear(z_q, qw(w1, cfg["se_bits"]), b1))
            h_q = qa(h, cfg["se_bits"], f"{tag}_h")
            s = torch.sigmoid(F.linear(h_q, qw(w2, cfg["se_bits"]), b2))
        else:
            h = F.relu6(F.linear(z, w1, b1))
            s = torch.sigmoid(F.linear(h, w2, b2))
        return feat * s.unsqueeze(-1).unsqueeze(-1)

    def run_stage(feat, stage, tag):
        # Shortcut: Conv + BN
        w_sc, b_sc = fuse_conv_bn(stage.shortcut[0], stage.shortcut[1])
        x_in = qa(feat, cfg.get("cnn_act_bits"), f"{tag}_in")
        sc = F.conv2d(
            x_in,
            qw(w_sc, cfg.get("cnn_bits"), cfg.get("cnn_pertensor", False)),
            b_sc,
            stride=stage.shortcut[0].stride,
            padding=stage.shortcut[0].padding,
        )
        # Main branch: Conv0+BN1+ReLU6 -> Conv3+BN4+ReLU6 -> SE
        w0, b0 = fuse_conv_bn(stage.conv[0], stage.conv[1])
        h = F.relu6(F.conv2d(
            x_in,
            qw(w0, cfg.get("cnn_bits"), cfg.get("cnn_pertensor", False)),
            b0,
            stride=stage.conv[0].stride,
            padding=stage.conv[0].padding,
        ))
        w3, b3 = fuse_conv_bn(stage.conv[3], stage.conv[4])
        h_in = qa(h, cfg.get("cnn_act_bits"), f"{tag}_mid")
        h = F.relu6(F.conv2d(
            h_in,
            qw(w3, cfg.get("cnn_bits"), cfg.get("cnn_pertensor", False)),
            b3,
            stride=stage.conv[3].stride,
            padding=stage.conv[3].padding,
        ))
        h = run_se(h, stage.conv[6], f"{tag}_se")
        return h + sc

    # 1. Input SE + 3 ResNet-SE stages
    h = run_se(x, model.input_channel_se, "in_se")
    h = run_stage(h, model.stage1, "s1")
    h = run_stage(h, model.stage2, "s2")
    h = run_stage(h, model.stage3, "s3")

    # 2. Frequency pool -> (B, T=28, C=72)
    seq = h.mean(dim=2).permute(0, 2, 1)  # (B, 28, 72)

    # 3. Manual BiGRU step-by-step
    B, T, D = seq.shape
    H_d = 36
    gru = model.gru
    w_ih_f = qw(gru.weight_ih_l0.detach(), cfg.get("gru_bits"), cfg.get("gru_pertensor", False))
    w_hh_f = qw(gru.weight_hh_l0.detach(), cfg.get("gru_bits"), cfg.get("gru_pertensor", False))
    b_ih_f = gru.bias_ih_l0.detach()
    b_hh_f = gru.bias_hh_l0.detach()

    w_ih_r = qw(gru.weight_ih_l0_reverse.detach(), cfg.get("gru_bits"), cfg.get("gru_pertensor", False))
    w_hh_r = qw(gru.weight_hh_l0_reverse.detach(), cfg.get("gru_bits"), cfg.get("gru_pertensor", False))
    b_ih_r = gru.bias_ih_l0_reverse.detach()
    b_hh_r = gru.bias_hh_l0_reverse.detach()

    def run_gru_dir(seq_in, w_ih, w_hh, b_ih, b_hh, reverse=False, tag="f"):
        h_t = torch.zeros(B, H_d, dtype=seq_in.dtype)
        outs = []
        steps = range(T - 1, -1, -1) if reverse else range(T)
        for t in steps:
            xt = qa(seq_in[:, t, :], cfg.get("gru_act_bits"), f"gru_{tag}_x")
            ht_in = qa(h_t, cfg.get("gru_act_bits"), f"gru_{tag}_h")
            gi = F.linear(xt, w_ih, b_ih)
            gh = F.linear(ht_in, w_hh, b_hh)
            r = torch.sigmoid(gi[:, :H_d] + gh[:, :H_d])
            z = torch.sigmoid(gi[:, H_d:2 * H_d] + gh[:, H_d:2 * H_d])
            n = torch.tanh(gi[:, 2 * H_d:] + r * gh[:, 2 * H_d:])
            if cfg.get("gru_quant_gates_state"):
                # Simulate harsh full-INT8 gate/state quantization (fixed [-1, 1] / [0, 1] 8-bit)
                r = (r * 127.0).round() / 127.0
                z = (z * 127.0).round() / 127.0
                n = (n * 127.0).round() / 127.0
                h_t = ((1.0 - z) * n + z * h_t)
                h_t = (h_t * 127.0).round().clamp(-127, 127) / 127.0
            else:
                h_t = (1.0 - z) * n + z * h_t
            outs.append(h_t)
        if reverse:
            outs.reverse()
        return torch.stack(outs, dim=1)

    out_f = run_gru_dir(seq, w_ih_f, w_hh_f, b_ih_f, b_hh_f, reverse=False, tag="f")
    out_r = run_gru_dir(seq, w_ih_r, w_hh_r, b_ih_r, b_hh_r, reverse=True, tag="r")
    gru_out = torch.cat([out_f, out_r], dim=-1)  # (B, 28, 72)

    # 4. Temporal Attention
    aw0, ab0 = model.temporal_attn[0].weight.detach(), model.temporal_attn[0].bias.detach()
    aw2, ab2 = model.temporal_attn[2].weight.detach(), model.temporal_attn[2].bias.detach()
    if cfg.get("attn_bits"):
        g_in = qa(gru_out, cfg["attn_bits"], "attn_in")
        ah = torch.tanh(F.linear(g_in, qw(aw0, cfg["attn_bits"], cfg.get("attn_pertensor", False)), ab0))
        ah_q = qa(ah, cfg["attn_bits"], "attn_h")
        e = F.linear(ah_q, qw(aw2, cfg["attn_bits"], cfg.get("attn_pertensor", False)), ab2)
    else:
        ah = torch.tanh(F.linear(gru_out, aw0, ab0))
        e = F.linear(ah, aw2, ab2)
    w_attn = torch.softmax(e, dim=1)  # (B, 28, 1)
    if cfg.get("attn_quant_softmax"):
        w_attn = (w_attn * 127.0).round() / 127.0
    ctx = (gru_out * w_attn).sum(dim=1)  # (B, 72)

    # 5. LayerNorm + Classifier MLP
    ln = model.classifier[0]
    ctx = F.layer_norm(ctx, (72,), ln.weight.detach(), ln.bias.detach(), ln.eps)
    cw1, cb1 = model.classifier[1].weight.detach(), model.classifier[1].bias.detach()
    cw4, cb4 = model.classifier[4].weight.detach(), model.classifier[4].bias.detach()
    ctx_q = qa(ctx, cfg.get("cls_act_bits"), "cls1_in")
    ch = F.relu6(F.linear(ctx_q, qw(cw1, cfg.get("cls_bits"), cfg.get("cls_pertensor", False)), cb1))
    ch_q = qa(ch, cfg.get("cls_act_bits"), "cls4_in")
    logits = F.linear(ch_q, qw(cw4, cfg.get("cls_bits"), cfg.get("cls_pertensor", False)), cb4)
    return logits


def calibrate_static_scales(model, X_cal):
    """Collects global static max-abs activation scales across calibration set (TFLite Micro style)."""
    scales = {}
    with torch.no_grad():
        h = model.input_channel_se(X_cal)
        scales["s1_in"] = float(h.abs().max())
        w0, b0 = fuse_conv_bn(model.stage1.conv[0], model.stage1.conv[1])
        scales["s1_mid"] = float(F.relu6(F.conv2d(h, w0, b0, stride=model.stage1.conv[0].stride, padding=model.stage1.conv[0].padding)).abs().max())
        h = model.stage1(h)
        scales["s2_in"] = float(h.abs().max())
        w0, b0 = fuse_conv_bn(model.stage2.conv[0], model.stage2.conv[1])
        scales["s2_mid"] = float(F.relu6(F.conv2d(h, w0, b0, stride=model.stage2.conv[0].stride, padding=model.stage2.conv[0].padding)).abs().max())
        h = model.stage2(h)
        scales["s3_in"] = float(h.abs().max())
        w0, b0 = fuse_conv_bn(model.stage3.conv[0], model.stage3.conv[1])
        scales["s3_mid"] = float(F.relu6(F.conv2d(h, w0, b0, stride=model.stage3.conv[0].stride, padding=model.stage3.conv[0].padding)).abs().max())
        h = model.stage3(h)
        seq = h.mean(dim=2).permute(0, 2, 1)
        scales["gru_f_x"] = float(seq.abs().max())
        scales["gru_r_x"] = float(seq.abs().max())
        scales["gru_f_h"] = 1.0
        scales["gru_r_h"] = 1.0
        gru_out, _ = model.gru(seq)
        scales["attn_in"] = float(gru_out.abs().max())
        scales["attn_h"] = 1.0
        w_attn = torch.softmax(model.temporal_attn(gru_out), dim=1)
        ctx = (gru_out * w_attn).sum(dim=1)
        ctx = model.classifier[0](ctx)
        scales["cls1_in"] = float(ctx.abs().max())
        ch = F.relu6(model.classifier[1](ctx))
        scales["cls4_in"] = float(ch.abs().max())
    return scales


def main():
    d = np.load(rrb.MAIN_CACHE)
    X8 = d["X"][:, :8]
    y = d["y"]

    configs = [
        ("1_FP32_Reference", {}),
        ("2_Shipped_ESP32S3_PIE_W8A8", dict(cnn_bits=8, cnn_act_bits=8, gru_bits=8, gru_act_bits=8, cls_bits=8, cls_act_bits=8)),
        ("3_Only_CNN_W8A8", dict(cnn_bits=8, cnn_act_bits=8)),
        ("4_Only_BiGRU_W8A8", dict(gru_bits=8, gru_act_bits=8)),
        ("5_Only_BiGRU_HardInt8GatesState", dict(gru_bits=8, gru_act_bits=8, gru_quant_gates_state=True)),
        ("6_Only_Attention_W8A8_Softmax", dict(attn_bits=8, attn_quant_softmax=True)),
        ("7_All_Layers_W8A8_Incl_SE_Attn_Gates", dict(cnn_bits=8, cnn_act_bits=8, se_bits=8, gru_bits=8, gru_act_bits=8, gru_quant_gates_state=True, attn_bits=8, attn_quant_softmax=True, cls_bits=8, cls_act_bits=8)),
        ("8_Naive_TFLM_PerTensor_Static_W8A8", dict(cnn_bits=8, cnn_act_bits=8, cnn_pertensor=True, se_bits=8, gru_bits=8, gru_act_bits=8, gru_pertensor=True, gru_quant_gates_state=True, attn_bits=8, attn_pertensor=True, attn_quant_softmax=True, cls_bits=8, cls_act_bits=8, cls_pertensor=True, use_static=True)),
        ("9_Stress_Only_CNN_W4A8", dict(cnn_bits=4, cnn_act_bits=8)),
        ("10_Stress_Only_BiGRU_W4A8", dict(gru_bits=4, gru_act_bits=8)),
        ("11_Stress_Only_Attn_W4A8", dict(attn_bits=4, attn_quant_softmax=True)),
        ("12_Stress_Full_W4A8", dict(cnn_bits=4, cnn_act_bits=8, gru_bits=4, gru_act_bits=8, attn_bits=4, cls_bits=4, cls_act_bits=8)),
    ]

    agg = {name: {"accs": [], "fr_tp": 0, "fr_n": 0, "agree": 0, "total": 0, "mean_ld": [], "max_ld": []} for name, _ in configs}

    for seed in SEEDS:
        ckpt = torch.load(os.path.join(OUT_DIR, f"best_audited_seed{seed}.pth"), map_location="cpu", weights_only=False)
        model = rrb.build_model("multimodal", 8)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        te_idx = ckpt["test_idx"]
        tr_idx = np.setdiff1d(np.arange(len(y)), te_idx)
        X_te = torch.from_numpy(np.ascontiguousarray(X8[te_idx]))
        y_te = y[te_idx]
        X_cal = torch.from_numpy(np.ascontiguousarray(X8[tr_idx[:256]]))
        static_scales = calibrate_static_scales(model, X_cal)

        with torch.no_grad():
            ref_logits = forward_dissected(model, X_te, {})
            ref_preds = ref_logits.argmax(1).numpy()

            for name, cfg in configs:
                sc = static_scales if cfg.get("use_static") else None
                logits = forward_dissected(model, X_te, cfg, static_scales=sc)
                preds = logits.argmax(1).numpy()
                ld = (logits - ref_logits).abs().max(dim=1).values.numpy()

                agg[name]["accs"].append(float(accuracy_score(y_te, preds)))
                fall_m = (y_te == 1)
                agg[name]["fr_tp"] += int((preds[fall_m] == 1).sum())
                agg[name]["fr_n"] += int(fall_m.sum())
                agg[name]["agree"] += int((preds == ref_preds).sum())
                agg[name]["total"] += len(y_te)
                agg[name]["mean_ld"].append(float(ld.mean()))
                agg[name]["max_ld"].append(float(ld.max()))

    print(f"{'Condition':40s} | {'5-Seed Acc':15s} | {'dAcc':7s} | {'FallRec':7s} | {'Agree/1120':12s} | {'Mean|dL|':8s} | {'Max|dL|':7s}")
    print("-" * 112)
    ref_mean = np.mean(agg["1_FP32_Reference"]["accs"])
    out = {}
    for name, _ in configs:
        a = agg[name]
        m = float(np.mean(a["accs"]))
        sd = float(np.std(a["accs"], ddof=1))
        da = (m - ref_mean) * 100.0
        fr = a["fr_tp"] / a["fr_n"] * 100.0
        ag = a["agree"] / a["total"] * 100.0
        mld = float(np.mean(a["mean_ld"]))
        xld = float(np.max(a["max_ld"]))
        out[name] = {
            "acc_mean": m, "acc_sd": sd, "delta_pp": da,
            "fall_recall": fr / 100.0, "agree_count": a["agree"], "agree_rate": ag / 100.0,
            "mean_max_logit_diff": mld, "worst_max_logit_diff": xld,
        }
        print(f"{name:40s} | {m*100:5.2f} +/- {sd*100:4.2f}% | {da:+6.2f} | {fr:6.2f}% | {a['agree']:4d} ({ag:5.2f}%) | {mld:8.4f} | {xld:7.4f}")

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved:", OUT_JSON)


if __name__ == "__main__":
    main()
