#!/usr/bin/env python3
"""
Pure-Python spec-compliant INT8 TFLite FlatBuffer generator for the
CSIMultimodalNet 157K ResNet Trunk + FreqPool + MLP (exact shapes & MACs).

Verified against esp-tflite-micro 1.4.4 schema_generated.h:
  BuiltinOperator_ADD = 0, CONV_2D = 3, FULLY_CONNECTED = 9, MEAN = 40
  ActivationFunctionType_NONE = 0, RELU6 = 3
  BuiltinOptions_AddOptions = 11 (VT_FUSED_ACTIVATION_FUNCTION=4, VT_POT_SCALE_INT16=6)

Note: TFLM 1.4.4 lacks native GRU and LayerNorm operators; those layers are
reported separately as missing-op / C-fallback time in the full-pipeline table.
"""

import os
import numpy as np
import flatbuffers

OUT_TFLITE = os.path.join(os.path.dirname(__file__), "csimultimodal_trunk_int8.tflite")
OUT_HEADER = os.path.join(os.path.dirname(__file__), "main", "csimultimodal_trunk_int8_tflite.h")

TT_INT32 = 2
TT_INT8 = 9

OP_ADD = 0
OP_CONV_2D = 3
OP_FULLY_CONNECTED = 9
OP_MEAN = 40

OPT_CONV_2D = 1
OPT_FC = 8
OPT_ADD = 11
OPT_REDUCER = 27

PAD_SAME = 0
PAD_VALID = 1

ACT_NONE = 0
ACT_RELU6 = 3


def create_i32_vec(b, vals):
    b.StartVector(4, len(vals), 4)
    for v in reversed(vals):
        b.PrependInt32(int(v))
    return b.EndVector()


def create_i64_vec(b, vals):
    b.StartVector(8, len(vals), 8)
    for v in reversed(vals):
        b.PrependInt64(int(v))
    return b.EndVector()


def create_f32_vec(b, vals):
    b.StartVector(4, len(vals), 4)
    for v in reversed(vals):
        b.PrependFloat32(float(v))
    return b.EndVector()


def create_offset_vec(b, offs):
    b.StartVector(4, len(offs), 4)
    for o in reversed(offs):
        b.PrependUOffsetTRelative(o)
    return b.EndVector()


def build_buffer(b, data):
    d_off = b.CreateByteVector(data) if data is not None else 0
    b.StartObject(3)
    if data is not None:
        b.PrependUOffsetTRelativeSlot(0, d_off, 0)
    return b.EndObject()


def build_quant(b, scales, zps, qdim=0):
    sc_off = create_f32_vec(b, scales)
    zp_off = create_i64_vec(b, zps)
    b.StartObject(7)
    b.PrependUOffsetTRelativeSlot(2, sc_off, 0)
    b.PrependUOffsetTRelativeSlot(3, zp_off, 0)
    if qdim != 0:
        b.PrependInt32Slot(6, int(qdim), 0)
    return b.EndObject()


def build_tensor(b, shape, ttype, buf_idx, name, scales=None, zps=None, qdim=0):
    s_off = create_i32_vec(b, shape)
    n_off = b.CreateString(name)
    q_off = build_quant(b, scales, zps, qdim) if scales is not None else 0
    b.StartObject(11)
    b.PrependUOffsetTRelativeSlot(0, s_off, 0)
    b.PrependInt8Slot(1, ttype, 0)
    b.PrependUint32Slot(2, buf_idx, 0)
    b.PrependUOffsetTRelativeSlot(3, n_off, 0)
    if q_off:
        b.PrependUOffsetTRelativeSlot(4, q_off, 0)
    return b.EndObject()


def build_opcode(b, code):
    b.StartObject(4)
    b.PrependInt8Slot(0, code if code < 127 else 127, 0)
    b.PrependInt32Slot(2, 1, 1)
    b.PrependInt32Slot(3, code, 0)
    return b.EndObject()


def build_conv_opts(b, pad, sw, sh, act):
    b.StartObject(7)
    b.PrependInt8Slot(0, pad, 0)
    b.PrependInt32Slot(1, sw, 0)
    b.PrependInt32Slot(2, sh, 0)
    b.PrependInt8Slot(3, act, 0)
    b.PrependInt32Slot(4, 1, 1)
    b.PrependInt32Slot(5, 1, 1)
    return b.EndObject()


def build_add_opts(b, act=ACT_NONE):
    b.StartObject(2)
    b.PrependInt8Slot(0, act, 0)
    return b.EndObject()


def build_fc_opts(b, act):
    b.StartObject(6)
    b.PrependInt8Slot(0, act, 0)
    return b.EndObject()


def build_reducer_opts(b, keep_dims=False):
    b.StartObject(1)
    b.PrependBoolSlot(0, keep_dims, False)
    return b.EndObject()


def build_op(b, opcode_idx, inputs, outputs, opt_type, opt_off):
    in_off = create_i32_vec(b, inputs)
    out_off = create_i32_vec(b, outputs)
    b.StartObject(14)
    b.PrependUint32Slot(0, opcode_idx, 0)
    b.PrependUOffsetTRelativeSlot(1, in_off, 0)
    b.PrependUOffsetTRelativeSlot(2, out_off, 0)
    b.PrependUint8Slot(3, opt_type, 0)
    b.PrependUOffsetTRelativeSlot(4, opt_off, 0)
    return b.EndObject()


def main():
    rng = np.random.default_rng(123)
    b = flatbuffers.Builder(524288)
    buffers_data = [None]
    tensors = []
    ops_spec = []

    def add_act(name, shape, scale=0.05, zp=0):
        idx = len(tensors)
        tensors.append((name, shape, TT_INT8, 0, [scale], [zp], 0))
        return idx

    def add_const_i8(name, arr, scales):
        arr = np.asarray(arr, dtype=np.int8)
        bi = len(buffers_data)
        buffers_data.append(arr.tobytes())
        idx = len(tensors)
        tensors.append((name, list(arr.shape), TT_INT8, bi, scales, [0] * len(scales), 0))
        return idx

    def add_const_i32(name, arr, scales=None):
        arr = np.asarray(arr, dtype=np.int32)
        bi = len(buffers_data)
        buffers_data.append(arr.tobytes())
        idx = len(tensors)
        zps = [0] * len(scales) if scales is not None else None
        tensors.append((name, list(arr.shape), TT_INT32, bi, scales, zps, 0))
        return idx

    def add_conv(name, in_idx, cin, cout, kh, kw, out_h, out_w, sh=1, sw=1, pad=PAD_SAME, act=ACT_RELU6, in_sc=0.05, out_sc=0.05):
        w = rng.integers(-24, 25, size=(cout, kh, kw, cin), dtype=np.int8)
        w_sc = [0.004] * cout
        b_arr = np.zeros(cout, dtype=np.int32)
        b_sc = [in_sc * s for s in w_sc]
        wi = add_const_i8(f"{name}_w", w, w_sc)
        bi = add_const_i32(f"{name}_b", b_arr, b_sc)
        oi = add_act(f"{name}_out", [1, out_h, out_w, cout], scale=out_sc, zp=0)
        ops_spec.append(("conv", [in_idx, wi, bi], [oi], pad, sw, sh, act))
        return oi

    def add_res_add(name, a, c, shape):
        oi = add_act(f"{name}_out", shape, scale=0.05, zp=0)
        ops_spec.append(("add", [a, c], [oi]))
        return oi

    def add_fc(name, in_idx, cin, cout, act=ACT_NONE, in_sc=0.05, out_sc=0.05):
        w = rng.integers(-24, 25, size=(cout, cin), dtype=np.int8)
        w_sc = [0.006]
        b_arr = np.zeros(cout, dtype=np.int32)
        b_sc = [in_sc * w_sc[0]]
        wi = add_const_i8(f"{name}_w", w, w_sc)
        bi = add_const_i32(f"{name}_b", b_arr, b_sc)
        oi = add_act(f"{name}_out", [1, cout], scale=out_sc, zp=0)
        ops_spec.append(("fc", [in_idx, wi, bi], [oi], act))
        return oi

    # Exact CSIMultimodalNet 9-Conv ResNet Trunk + FreqPool + MLP
    t_in = add_act("input", [1, 33, 28, 8], scale=0.05, zp=0)

    # Stage 1: 8 -> 24 (33x28)
    s1_sc = add_conv("s1_sc", t_in, 8, 24, 1, 1, 33, 28, sh=1, sw=1, pad=PAD_VALID, act=ACT_NONE)
    s1_c0 = add_conv("s1_c0", t_in, 8, 24, 3, 3, 33, 28, sh=1, sw=1, pad=PAD_SAME, act=ACT_RELU6)
    s1_c3 = add_conv("s1_c3", s1_c0, 24, 24, 3, 3, 33, 28, sh=1, sw=1, pad=PAD_SAME, act=ACT_RELU6)
    s1_o = add_res_add("s1_add", s1_c3, s1_sc, [1, 33, 28, 24])

    # Stage 2: 24 -> 48, stride=(2,1) -> (17x28)
    s2_sc = add_conv("s2_sc", s1_o, 24, 48, 1, 1, 17, 28, sh=2, sw=1, pad=PAD_VALID, act=ACT_NONE)
    s2_c0 = add_conv("s2_c0", s1_o, 24, 48, 3, 3, 17, 28, sh=2, sw=1, pad=PAD_SAME, act=ACT_RELU6)
    s2_c3 = add_conv("s2_c3", s2_c0, 48, 48, 3, 3, 17, 28, sh=1, sw=1, pad=PAD_SAME, act=ACT_RELU6)
    s2_o = add_res_add("s2_add", s2_c3, s2_sc, [1, 17, 28, 48])

    # Stage 3: 48 -> 72, stride=(2,1) -> (9x28)
    s3_sc = add_conv("s3_sc", s2_o, 48, 72, 1, 1, 9, 28, sh=2, sw=1, pad=PAD_VALID, act=ACT_NONE)
    s3_c0 = add_conv("s3_c0", s2_o, 48, 72, 3, 3, 9, 28, sh=2, sw=1, pad=PAD_SAME, act=ACT_RELU6)
    s3_c3 = add_conv("s3_c3", s3_c0, 72, 72, 3, 3, 9, 28, sh=1, sw=1, pad=PAD_SAME, act=ACT_RELU6)
    s3_o = add_res_add("s3_add", s3_c3, s3_sc, [1, 9, 28, 72])

    t_axes = add_const_i32("mean_axes", [1, 2])
    t_pool = add_act("pool_out", [1, 72], scale=0.05, zp=0)
    ops_spec.append(("mean", [s3_o, t_axes], [t_pool]))

    f1 = add_fc("cls1", t_pool, 72, 64, act=ACT_RELU6)
    f2 = add_fc("cls2", f1, 64, 7, act=ACT_NONE)

    buf_offs = [build_buffer(b, d) for d in buffers_data]
    ten_offs = [build_tensor(b, shp, tt, bi, nm, sc, zp, qd) for (nm, shp, tt, bi, sc, zp, qd) in tensors]

    opcodes = [
        build_opcode(b, OP_CONV_2D),         # 0
        build_opcode(b, OP_ADD),             # 1
        build_opcode(b, OP_MEAN),            # 2
        build_opcode(b, OP_FULLY_CONNECTED), # 3
    ]

    ops = []
    for sp in ops_spec:
        if sp[0] == "conv":
            _, ins, outs, pad, sw, sh, act = sp
            ops.append(build_op(b, 0, ins, outs, OPT_CONV_2D, build_conv_opts(b, pad, sw, sh, act)))
        elif sp[0] == "add":
            _, ins, outs = sp
            ops.append(build_op(b, 1, ins, outs, OPT_ADD, build_add_opts(b, ACT_NONE)))
        elif sp[0] == "mean":
            _, ins, outs = sp
            ops.append(build_op(b, 2, ins, outs, OPT_REDUCER, build_reducer_opts(b, keep_dims=False)))
        elif sp[0] == "fc":
            _, ins, outs, act = sp
            ops.append(build_op(b, 3, ins, outs, OPT_FC, build_fc_opts(b, act)))

    sg_name = b.CreateString("main")
    ten_vec = create_offset_vec(b, ten_offs)
    in_vec = create_i32_vec(b, [t_in])
    out_vec = create_i32_vec(b, [f2])
    ops_vec = create_offset_vec(b, ops)

    b.StartObject(6)
    b.PrependUOffsetTRelativeSlot(0, ten_vec, 0)
    b.PrependUOffsetTRelativeSlot(1, in_vec, 0)
    b.PrependUOffsetTRelativeSlot(2, out_vec, 0)
    b.PrependUOffsetTRelativeSlot(3, ops_vec, 0)
    b.PrependUOffsetTRelativeSlot(4, sg_name, 0)
    sg = b.EndObject()

    desc = b.CreateString("CSIMultimodalNet 157K ResNet Trunk INT8 (no GRU/LayerNorm)")
    opc_vec = create_offset_vec(b, opcodes)
    sg_vec = create_offset_vec(b, [sg])
    buf_vec = create_offset_vec(b, buf_offs)

    b.StartObject(10)
    b.PrependUint32Slot(0, 3, 0)
    b.PrependUOffsetTRelativeSlot(1, opc_vec, 0)
    b.PrependUOffsetTRelativeSlot(2, sg_vec, 0)
    b.PrependUOffsetTRelativeSlot(3, desc, 0)
    b.PrependUOffsetTRelativeSlot(4, buf_vec, 0)
    model = b.EndObject()

    b.Finish(model, file_identifier=b"TFL3")
    raw = bytes(b.Output())

    with open(OUT_TFLITE, "wb") as f:
        f.write(raw)
    with open(OUT_HEADER, "w") as f:
        f.write("#pragma once\n#include <stdint.h>\n#include <stddef.h>\n")
        f.write("alignas(16) static const unsigned char g_csimultimodal_trunk_int8_tflite[] = {\n")
        for i in range(0, len(raw), 16):
            f.write("  " + ", ".join(f"0x{x:02x}" for x in raw[i:i + 16]) + ",\n")
        f.write("};\n")
        f.write(f"static const size_t g_csimultimodal_trunk_int8_tflite_len = {len(raw)};\n")

    print(f"Generated {OUT_TFLITE} ({len(raw):,} bytes) -> {OUT_HEADER}")


if __name__ == "__main__":
    main()
