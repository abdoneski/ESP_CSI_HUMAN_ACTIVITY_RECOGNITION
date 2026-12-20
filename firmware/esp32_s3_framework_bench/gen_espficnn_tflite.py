#!/usr/bin/env python3
"""
Pure-Python spec-compliant INT8 TFLite FlatBuffer generator for ESPFiCNN (28K)
verified directly against esp-tflite-micro 1.4.4 schema_generated.h (no TensorFlow required).

Topology (matches run_rigorous_benchmarks.py ESPFiCNN exactly):
  Input [1, 33, 28, 3] (INT8)
  -> Conv2D(3->16, 3x3, SAME, s=1) + ReLU   -> [1, 33, 28, 16]
  -> MaxPool2D(2x2, VALID, s=2)             -> [1, 16, 14, 16]
  -> Conv2D(16->32, 3x3, SAME, s=1) + ReLU  -> [1, 16, 14, 32]
  -> MaxPool2D(2x2, VALID, s=2)             -> [1, 8, 7, 32]
  -> Conv2D(32->64, 3x3, SAME, s=1) + ReLU  -> [1, 8, 7, 64]
  -> MEAN(axes=[1,2], keep_dims=false)      -> [1, 64]
  -> FullyConnected(64->64) + ReLU          -> [1, 64]
  -> FullyConnected(64->7)                  -> [1, 7]
"""

import os
import numpy as np
import flatbuffers

OUT_TFLITE = os.path.join(os.path.dirname(__file__), "espficnn_int8.tflite")
OUT_HEADER = os.path.join(os.path.dirname(__file__), "main", "espficnn_int8_tflite.h")

# Exact enums from esp-tflite-micro 1.4.4 schema_generated.h
TT_FLOAT32 = 0
TT_INT32 = 2
TT_INT8 = 9

OP_CONV_2D = 3
OP_FULLY_CONNECTED = 9
OP_MAX_POOL_2D = 17
OP_MEAN = 40

OPT_CONV_2D = 1
OPT_POOL_2D = 5
OPT_FC = 8
OPT_REDUCER = 27

PAD_SAME = 0
PAD_VALID = 1

ACT_NONE = 0
ACT_RELU = 1


def create_bytes_vec(b, data: bytes):
    return b.CreateByteVector(data)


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


def build_buffer(b, data: bytes | None):
    d_off = create_bytes_vec(b, data) if data is not None else 0
    b.StartObject(3)
    if data is not None:
        b.PrependUOffsetTRelativeSlot(0, d_off, 0)
    return b.EndObject()


def build_quant(b, scales, zps, qdim=0):
    sc_off = create_f32_vec(b, scales)
    zp_off = create_i64_vec(b, zps)
    b.StartObject(7)
    b.PrependUOffsetTRelativeSlot(2, sc_off, 0)   # VT_SCALE = 8
    b.PrependUOffsetTRelativeSlot(3, zp_off, 0)   # VT_ZERO_POINT = 10
    if qdim != 0:
        b.PrependInt32Slot(6, int(qdim), 0)       # VT_QUANTIZED_DIMENSION = 16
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
    dep = code if code < 127 else 127
    b.PrependInt8Slot(0, dep, 0)    # VT_DEPRECATED_BUILTIN_CODE = 4
    b.PrependInt32Slot(2, 1, 1)     # VT_VERSION = 8
    b.PrependInt32Slot(3, code, 0)  # VT_BUILTIN_CODE = 10
    return b.EndObject()


def build_conv_opts(b, pad, sw, sh, act):
    b.StartObject(7)
    b.PrependInt8Slot(0, pad, 0)    # VT_PADDING = 4
    b.PrependInt32Slot(1, sw, 0)    # VT_STRIDE_W = 6
    b.PrependInt32Slot(2, sh, 0)    # VT_STRIDE_H = 8
    b.PrependInt8Slot(3, act, 0)    # VT_FUSED_ACTIVATION_FUNCTION = 10
    b.PrependInt32Slot(4, 1, 1)     # VT_DILATION_W = 12
    b.PrependInt32Slot(5, 1, 1)     # VT_DILATION_H = 14
    return b.EndObject()


def build_pool_opts(b, pad, sw, sh, fw, fh, act):
    b.StartObject(6)
    b.PrependInt8Slot(0, pad, 0)
    b.PrependInt32Slot(1, sw, 0)
    b.PrependInt32Slot(2, sh, 0)
    b.PrependInt32Slot(3, fw, 0)
    b.PrependInt32Slot(4, fh, 0)
    b.PrependInt8Slot(5, act, 0)
    return b.EndObject()


def build_fc_opts(b, act):
    b.StartObject(6)
    b.PrependInt8Slot(0, act, 0)    # VT_FUSED_ACTIVATION_FUNCTION = 4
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
    rng = np.random.default_rng(42)
    b = flatbuffers.Builder(131072)

    # Buffer 0 is always empty sentinel per TFLite spec
    buffers_data = [None]
    tensors = []

    def add_act(name, shape, scale=0.05, zp=0):
        idx = len(tensors)
        tensors.append((name, shape, TT_INT8, 0, [scale], [zp], 0))
        return idx

    def add_const_i8(name, arr, scales, qdim=0):
        arr = np.asarray(arr, dtype=np.int8)
        buf_idx = len(buffers_data)
        buffers_data.append(arr.tobytes())
        idx = len(tensors)
        tensors.append((name, list(arr.shape), TT_INT8, buf_idx, scales, [0] * len(scales), qdim))
        return idx

    def add_const_i32(name, arr, scales=None, qdim=0):
        arr = np.asarray(arr, dtype=np.int32)
        buf_idx = len(buffers_data)
        buffers_data.append(arr.tobytes())
        idx = len(tensors)
        zps = [0] * len(scales) if scales is not None else None
        tensors.append((name, list(arr.shape), TT_INT32, buf_idx, scales, zps, qdim))
        return idx

    def add_conv(name, in_idx, cin, cout, out_h, out_w, in_sc=0.05, out_sc=0.05):
        # TFLite Conv2D filter layout: [Cout, KH, KW, Cin]
        w = rng.integers(-32, 33, size=(cout, 3, 3, cin), dtype=np.int8)
        w_sc = [0.004] * cout
        b_arr = np.zeros(cout, dtype=np.int32)
        b_sc = [in_sc * s for s in w_sc]
        wi = add_const_i8(f"{name}_w", w, w_sc, qdim=0)
        bi = add_const_i32(f"{name}_b", b_arr, b_sc, qdim=0)
        oi = add_act(f"{name}_out", [1, out_h, out_w, cout], scale=out_sc, zp=-128)
        return wi, bi, oi

    def add_fc(name, in_idx, cin, cout, act_zp=0, in_sc=0.05, out_sc=0.05):
        # TFLite FC filter layout: [Cout, Cin]
        w = rng.integers(-32, 33, size=(cout, cin), dtype=np.int8)
        w_sc = [0.008]
        b_arr = np.zeros(cout, dtype=np.int32)
        b_sc = [in_sc * w_sc[0]]
        wi = add_const_i8(f"{name}_w", w, w_sc, qdim=0)
        bi = add_const_i32(f"{name}_b", b_arr, b_sc, qdim=0)
        oi = add_act(f"{name}_out", [1, cout], scale=out_sc, zp=act_zp)
        return wi, bi, oi

    t_in = add_act("input", [1, 33, 28, 3], scale=0.05, zp=0)
    c1w, c1b, c1o = add_conv("c1", t_in, 3, 16, 33, 28)
    p1o = add_act("p1_out", [1, 16, 14, 16], scale=0.05, zp=-128)
    c2w, c2b, c2o = add_conv("c2", p1o, 16, 32, 16, 14)
    p2o = add_act("p2_out", [1, 8, 7, 32], scale=0.05, zp=-128)
    c3w, c3b, c3o = add_conv("c3", p2o, 32, 64, 8, 7)

    t_axes = add_const_i32("mean_axes", [1, 2])
    gapo = add_act("gap_out", [1, 64], scale=0.05, zp=-128)

    fc1w, fc1b, fc1o = add_fc("fc1", gapo, 64, 64, act_zp=-128)
    fc2w, fc2b, fc2o = add_fc("fc2", fc1o, 64, 7, act_zp=0)

    # Build buffers, tensors, opcodes, operators
    buf_offs = [build_buffer(b, d) for d in buffers_data]
    ten_offs = [build_tensor(b, shp, tt, bi, nm, sc, zp, qd) for (nm, shp, tt, bi, sc, zp, qd) in tensors]

    opcodes = [
        build_opcode(b, OP_CONV_2D),         # 0
        build_opcode(b, OP_MAX_POOL_2D),     # 1
        build_opcode(b, OP_MEAN),            # 2
        build_opcode(b, OP_FULLY_CONNECTED), # 3
    ]

    ops = [
        build_op(b, 0, [t_in, c1w, c1b], [c1o], OPT_CONV_2D, build_conv_opts(b, PAD_SAME, 1, 1, ACT_RELU)),
        build_op(b, 1, [c1o], [p1o], OPT_POOL_2D, build_pool_opts(b, PAD_VALID, 2, 2, 2, 2, ACT_NONE)),
        build_op(b, 0, [p1o, c2w, c2b], [c2o], OPT_CONV_2D, build_conv_opts(b, PAD_SAME, 1, 1, ACT_RELU)),
        build_op(b, 1, [c2o], [p2o], OPT_POOL_2D, build_pool_opts(b, PAD_VALID, 2, 2, 2, 2, ACT_NONE)),
        build_op(b, 0, [p2o, c3w, c3b], [c3o], OPT_CONV_2D, build_conv_opts(b, PAD_SAME, 1, 1, ACT_RELU)),
        build_op(b, 2, [c3o, t_axes], [gapo], OPT_REDUCER, build_reducer_opts(b, keep_dims=False)),
        build_op(b, 3, [gapo, fc1w, fc1b], [fc1o], OPT_FC, build_fc_opts(b, ACT_RELU)),
        build_op(b, 3, [fc1o, fc2w, fc2b], [fc2o], OPT_FC, build_fc_opts(b, ACT_NONE)),
    ]

    sg_name = b.CreateString("main")
    ten_vec = create_offset_vec(b, ten_offs)
    in_vec = create_i32_vec(b, [t_in])
    out_vec = create_i32_vec(b, [fc2o])
    ops_vec = create_offset_vec(b, ops)

    b.StartObject(6)
    b.PrependUOffsetTRelativeSlot(0, ten_vec, 0)
    b.PrependUOffsetTRelativeSlot(1, in_vec, 0)
    b.PrependUOffsetTRelativeSlot(2, out_vec, 0)
    b.PrependUOffsetTRelativeSlot(3, ops_vec, 0)
    b.PrependUOffsetTRelativeSlot(4, sg_name, 0)
    sg = b.EndObject()

    desc = b.CreateString("ESPFiCNN 28K INT8 benchmark (exact topology)")
    opc_vec = create_offset_vec(b, opcodes)
    sg_vec = create_offset_vec(b, [sg])
    buf_vec = create_offset_vec(b, buf_offs)

    b.StartObject(10)
    b.PrependUint32Slot(0, 3, 0)              # version = 3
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
        f.write(f"alignas(16) static const unsigned char g_espficnn_int8_tflite[] = {{\n")
        for i in range(0, len(raw), 16):
            chunk = ", ".join(f"0x{x:02x}" for x in raw[i:i + 16])
            f.write(f"  {chunk},\n")
        f.write("};\n")
        f.write(f"static const size_t g_espficnn_int8_tflite_len = {len(raw)};\n")

    print(f"Generated {OUT_TFLITE} ({len(raw):,} bytes) -> {OUT_HEADER}")


if __name__ == "__main__":
    main()
