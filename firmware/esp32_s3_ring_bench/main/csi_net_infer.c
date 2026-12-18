#include "csi_net_infer.h"
#include "csi_net_weights.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>

#ifdef ESP_PLATFORM
#include "esp_attr.h"
#else
#define EXT_RAM_BSS_ATTR
#endif

static inline float relu6f(float x) {
    if (x < 0.0f) return 0.0f;
    if (x > 6.0f) return 6.0f;
    return x;
}

static inline float sigmoidf_fast(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

/* Activation ping-pong + shortcut scratch buffers shared with Feature Extraction via union:
 * Max Stage size is Stage 2: 48 * 17 * 28 = 22,848 floats (91.4 KB)
 * Total inference workspace: 3 * 22,848 * 4 = 274.2 KB
 * Feature Extraction phase_san matrix: 950 * 52 * 4 = 197.6 KB (fits inside g_scratch!) */
#define MAX_ACT_SIZE (48 * 17 * 28)

EXT_RAM_BSS_ATTR static union {
    struct {
        float buf_a[MAX_ACT_SIZE];
        float buf_b[MAX_ACT_SIZE];
        float buf_sc[MAX_ACT_SIZE];
    } net;
    struct {
        float ph_san[950][52];
    } fe;
} g_scratch;

#define g_buf_a  (g_scratch.net.buf_a)
#define g_buf_b  (g_scratch.net.buf_b)
#define g_buf_sc (g_scratch.net.buf_sc)

static int8_t g_act_q[MAX_ACT_SIZE];

/* Static per-subcarrier work buffers for feature extraction (avoids FreeRTOS stack overflow) */
static float g_col_amp[950], g_col_amp_norm[950], g_col_dwt[950];
static float g_col_re[950], g_col_im[950];
static float g_prev_raw_re[950], g_prev_raw_im[950];
static float g_conj_re[950], g_conj_im[950];
static float g_dwt_tmp[950], g_dwt_a1[480], g_dwt_a2[245], g_dwt_a3[128], g_dwt_up2[256], g_dwt_up1[512];

/* ---------- Shared Small FP32 Layers (SE, Attention, Linear) ---------- */

static void se_block_fp32(float *x, int C, int H, int W,
                          const float *w1, const float *b1, int mid,
                          const float *w2, const float *b2) {
    float z[72], h[24], s[72];
    float inv_hw = 1.0f / (float)(H * W);
    int hw = H * W;
    for (int c = 0; c < C; c++) {
        const float *xc = x + c * hw;
        float acc = 0.0f;
        for (int i = 0; i < hw; i++) acc += xc[i];
        z[c] = acc * inv_hw;
    }
    for (int m = 0; m < mid; m++) {
        float acc = b1[m];
        const float *wm = w1 + m * C;
        for (int c = 0; c < C; c++) acc += wm[c] * z[c];
        h[m] = relu6f(acc);
    }
    for (int c = 0; c < C; c++) {
        float acc = b2[c];
        const float *wc = w2 + c * mid;
        for (int m = 0; m < mid; m++) acc += wc[m] * h[m];
        s[c] = sigmoidf_fast(acc);
    }
    for (int c = 0; c < C; c++) {
        float sc = s[c];
        float *xc = x + c * hw;
        for (int i = 0; i < hw; i++) xc[i] *= sc;
    }
}

static void linear_fp32(const float *x, float *y, int in_f, int out_f,
                        const float *w, const float *b) {
    for (int o = 0; o < out_f; o++) {
        float acc = b[o];
        const float *wo = w + o * in_f;
        for (int i = 0; i < in_f; i++) acc += wo[i] * x[i];
        y[o] = acc;
    }
}

#ifndef CSI_WEIGHTS_INT8_ONLY
static void conv2d_fp32(const float *in, float *out,
                        int Cin, int H, int W,
                        int Cout, int ksize, int stride_h, int pad,
                        const float *w, const float *b, int apply_relu6) {
    int Hout = (ksize == 1) ? ((H - 1) / stride_h + 1) : ((H + 2 * pad - ksize) / stride_h + 1);
    int Wout = W;
    int hw_in = H * W;
    int hw_out = Hout * Wout;

    if (ksize == 1) {
        for (int co = 0; co < Cout; co++) {
            float bias = b[co];
            const float *w_co = w + co * Cin;
            float *out_co = out + co * hw_out;
            for (int oh = 0; oh < Hout; oh++) {
                int ih = oh * stride_h;
                for (int ow = 0; ow < Wout; ow++) {
                    float acc = bias;
                    int in_off = ih * W + ow;
                    for (int ci = 0; ci < Cin; ci++) {
                        acc += w_co[ci] * in[ci * hw_in + in_off];
                    }
                    out_co[oh * Wout + ow] = apply_relu6 ? relu6f(acc) : acc;
                }
            }
        }
        return;
    }

    for (int co = 0; co < Cout; co++) {
        float bias = b[co];
        const float *w_co = w + co * Cin * 9;
        float *out_co = out + co * hw_out;
        for (int oh = 0; oh < Hout; oh++) {
            int ih0 = oh * stride_h - pad;
            for (int ow = 0; ow < Wout; ow++) {
                int iw0 = ow - pad;
                float acc = bias;
                for (int ci = 0; ci < Cin; ci++) {
                    const float *in_ci = in + ci * hw_in;
                    const float *wc = w_co + ci * 9;
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = ih0 + kh;
                        if ((unsigned)ih < (unsigned)H) {
                            const float *row = in_ci + ih * W;
                            const float *wr = wc + kh * 3;
                            for (int kw = 0; kw < 3; kw++) {
                                int iw = iw0 + kw;
                                if ((unsigned)iw < (unsigned)W) {
                                    acc += wr[kw] * row[iw];
                                }
                            }
                        }
                    }
                }
                out_co[oh * Wout + ow] = apply_relu6 ? relu6f(acc) : acc;
            }
        }
    }
}
#endif

/* ---------- INT8 Quantized Helpers (Symm per-channel weights + Dynamic Symm Int8 activations) ---------- */

static inline float quantize_symm_int8(const float *x, int8_t *q, int n) {
    float amax = 1e-12f;
    for (int i = 0; i < n; i++) {
        float v = fabsf(x[i]);
        if (v > amax) amax = v;
    }
    float scale = amax / 127.0f;
    float inv_scale = 127.0f / amax;
    for (int i = 0; i < n; i++) {
        float r = x[i] * inv_scale;
        int v = (int)(r >= 0.0f ? (r + 0.5f) : (r - 0.5f));
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[i] = (int8_t)v;
    }
    return scale;
}

static void conv2d_int8(const float *in, float *out,
                        int Cin, int H, int W,
                        int Cout, int ksize, int stride_h, int pad,
                        const int8_t *wq, const float *w_scales, const float *b, int apply_relu6) {
    int Hout = (ksize == 1) ? ((H - 1) / stride_h + 1) : ((H + 2 * pad - ksize) / stride_h + 1);
    int Wout = W;
    int hw_in = H * W;
    int hw_out = Hout * Wout;

    float in_scale = quantize_symm_int8(in, g_act_q, Cin * hw_in);

    if (ksize == 1) {
        for (int co = 0; co < Cout; co++) {
            float comb_scale = in_scale * w_scales[co];
            float bias = b[co];
            const int8_t *w_co = wq + co * Cin;
            float *out_co = out + co * hw_out;
            for (int oh = 0; oh < Hout; oh++) {
                int ih = oh * stride_h;
                for (int ow = 0; ow < Wout; ow++) {
                    int32_t acc = 0;
                    int in_off = ih * W + ow;
                    for (int ci = 0; ci < Cin; ci++) {
                        acc += (int32_t)w_co[ci] * (int32_t)g_act_q[ci * hw_in + in_off];
                    }
                    float val = (float)acc * comb_scale + bias;
                    out_co[oh * Wout + ow] = apply_relu6 ? relu6f(val) : val;
                }
            }
        }
        return;
    }

    for (int co = 0; co < Cout; co++) {
        float comb_scale = in_scale * w_scales[co];
        float bias = b[co];
        const int8_t *w_co = wq + co * Cin * 9;
        float *out_co = out + co * hw_out;
        for (int oh = 0; oh < Hout; oh++) {
            int ih0 = oh * stride_h - pad;
            for (int ow = 0; ow < Wout; ow++) {
                int iw0 = ow - pad;
                int32_t acc = 0;
                for (int ci = 0; ci < Cin; ci++) {
                    const int8_t *in_ci = g_act_q + ci * hw_in;
                    const int8_t *wc = w_co + ci * 9;
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = ih0 + kh;
                        if ((unsigned)ih < (unsigned)H) {
                            const int8_t *row = in_ci + ih * W;
                            const int8_t *wr = wc + kh * 3;
                            for (int kw = 0; kw < 3; kw++) {
                                int iw = iw0 + kw;
                                if ((unsigned)iw < (unsigned)W) {
                                    acc += (int32_t)wr[kw] * (int32_t)row[iw];
                                }
                            }
                        }
                    }
                }
                float val = (float)acc * comb_scale + bias;
                out_co[oh * Wout + ow] = apply_relu6 ? relu6f(val) : val;
            }
        }
    }
}

static void linear_int8(const float *x, float *y, int in_f, int out_f,
                        const int8_t *wq, const float *w_scales, const float *b) {
    int8_t xq[72];
    float x_scale = quantize_symm_int8(x, xq, in_f);
    for (int o = 0; o < out_f; o++) {
        int32_t acc = 0;
        const int8_t *wo = wq + o * in_f;
        for (int i = 0; i < in_f; i++) acc += (int32_t)wo[i] * (int32_t)xq[i];
        y[o] = (float)acc * (x_scale * w_scales[o]) + b[o];
    }
}

static void gru_step(const float *x, float *h_prev, int in_d, int hid_d,
                     const float *w_ih, const float *b_ih,
                     const float *w_hh, const float *b_hh,
                     const int8_t *w_ih_q, const float *w_ih_s,
                     const int8_t *w_hh_q, const float *w_hh_s, int use_int8) {
    float ih[108], hh[108], h_new[36];
    if (!use_int8) {
        linear_fp32(x, ih, in_d, 3 * hid_d, w_ih, b_ih);
        linear_fp32(h_prev, hh, hid_d, 3 * hid_d, w_hh, b_hh);
    } else {
        linear_int8(x, ih, in_d, 3 * hid_d, w_ih_q, w_ih_s, b_ih);
        linear_int8(h_prev, hh, hid_d, 3 * hid_d, w_hh_q, w_hh_s, b_hh);
    }
    for (int i = 0; i < hid_d; i++) {
        float r = sigmoidf_fast(ih[i] + hh[i]);
        float z = sigmoidf_fast(ih[hid_d + i] + hh[hid_d + i]);
        float n = tanhf(ih[2 * hid_d + i] + r * hh[2 * hid_d + i]);
        h_new[i] = (1.0f - z) * n + z * h_prev[i];
    }
    memcpy(h_prev, h_new, hid_d * sizeof(float));
}

static float g_seq[28][72];
static float g_gru_out[28][72];

#ifndef CSI_WEIGHTS_INT8_ONLY
void csi_net_forward_fp32(const float *input_8x33x28, float *logits_7) {
    memcpy(g_buf_a, input_8x33x28, 8 * 33 * 28 * sizeof(float));
    se_block_fp32(g_buf_a, 8, 33, 28,
                  w_in_se_fc2_w, w_in_se_fc2_b, 4,
                  w_in_se_fc4_w, w_in_se_fc4_b);

    conv2d_fp32(g_buf_a, g_buf_sc, 8, 33, 28, 24, 1, 1, 0, w_s1_sc_w, w_s1_sc_b, 0);
    conv2d_fp32(g_buf_a, g_buf_b,  8, 33, 28, 24, 3, 1, 1, w_s1_c0_w, w_s1_c0_b, 1);
    conv2d_fp32(g_buf_b, g_buf_a, 24, 33, 28, 24, 3, 1, 1, w_s1_c3_w, w_s1_c3_b, 1);
    se_block_fp32(g_buf_a, 24, 33, 28, w_s1_se2_w, w_s1_se2_b, 6, w_s1_se4_w, w_s1_se4_b);
    for (int i = 0; i < 24 * 33 * 28; i++) g_buf_a[i] += g_buf_sc[i];

    conv2d_fp32(g_buf_a, g_buf_sc, 24, 33, 28, 48, 1, 2, 0, w_s2_sc_w, w_s2_sc_b, 0);
    conv2d_fp32(g_buf_a, g_buf_b,  24, 33, 28, 48, 3, 2, 1, w_s2_c0_w, w_s2_c0_b, 1);
    conv2d_fp32(g_buf_b, g_buf_a,  48, 17, 28, 48, 3, 1, 1, w_s2_c3_w, w_s2_c3_b, 1);
    se_block_fp32(g_buf_a, 48, 17, 28, w_s2_se2_w, w_s2_se2_b, 12, w_s2_se4_w, w_s2_se4_b);
    for (int i = 0; i < 48 * 17 * 28; i++) g_buf_a[i] += g_buf_sc[i];

    conv2d_fp32(g_buf_a, g_buf_sc, 48, 17, 28, 72, 1, 2, 0, w_s3_sc_w, w_s3_sc_b, 0);
    conv2d_fp32(g_buf_a, g_buf_b,  48, 17, 28, 72, 3, 2, 1, w_s3_c0_w, w_s3_c0_b, 1);
    conv2d_fp32(g_buf_b, g_buf_a,  72,  9, 28, 72, 3, 1, 1, w_s3_c3_w, w_s3_c3_b, 1);
    se_block_fp32(g_buf_a, 72, 9, 28, w_s3_se2_w, w_s3_se2_b, 18, w_s3_se4_w, w_s3_se4_b);
    for (int i = 0; i < 72 * 9 * 28; i++) g_buf_a[i] += g_buf_sc[i];

    for (int c = 0; c < 72; c++) {
        for (int t = 0; t < 28; t++) {
            float acc = 0.0f;
            for (int f = 0; f < 9; f++) acc += g_buf_a[(c * 9 + f) * 28 + t];
            g_seq[t][c] = acc / 9.0f;
        }
    }

    float h_fwd[36] = {0}, h_bwd[36] = {0};
    for (int t = 0; t < 28; t++) {
        gru_step(g_seq[t], h_fwd, 72, 36,
                 w_gru_w_ih, w_gru_b_ih, w_gru_w_hh, w_gru_b_hh,
                 NULL, NULL, NULL, NULL, 0);
        memcpy(&g_gru_out[t][0], h_fwd, 36 * sizeof(float));
    }
    for (int t = 27; t >= 0; t--) {
        gru_step(g_seq[t], h_bwd, 72, 36,
                 w_gru_w_ih_rev, w_gru_b_ih_rev, w_gru_w_hh_rev, w_gru_b_hh_rev,
                 NULL, NULL, NULL, NULL, 0);
        memcpy(&g_gru_out[t][36], h_bwd, 36 * sizeof(float));
    }

    float attn_e[28], max_e = -1e30f;
    for (int t = 0; t < 28; t++) {
        float h_a[32], score[1];
        linear_fp32(g_gru_out[t], h_a, 72, 32, w_attn0_w, w_attn0_b);
        for (int i = 0; i < 32; i++) h_a[i] = tanhf(h_a[i]);
        linear_fp32(h_a, score, 32, 1, w_attn2_w, w_attn2_b);
        attn_e[t] = score[0];
        if (score[0] > max_e) max_e = score[0];
    }
    float sum_exp = 0.0f;
    for (int t = 0; t < 28; t++) {
        attn_e[t] = expf(attn_e[t] - max_e);
        sum_exp += attn_e[t];
    }
    float ctx[72] = {0};
    for (int t = 0; t < 28; t++) {
        float w = attn_e[t] / sum_exp;
        for (int i = 0; i < 72; i++) ctx[i] += w * g_gru_out[t][i];
    }

    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < 72; i++) mean += ctx[i];
    mean /= 72.0f;
    for (int i = 0; i < 72; i++) {
        float d = ctx[i] - mean;
        var += d * d;
    }
    var /= 72.0f;
    float inv_sd = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < 72; i++) ctx[i] = ((ctx[i] - mean) * inv_sd) * w_cls_ln_w[i] + w_cls_ln_b[i];

    float cls_h[64];
    linear_fp32(ctx, cls_h, 72, 64, w_cls1_w, w_cls1_b);
    for (int i = 0; i < 64; i++) cls_h[i] = relu6f(cls_h[i]);
    linear_fp32(cls_h, logits_7, 64, 7, w_cls4_w, w_cls4_b);
}
#endif

void csi_net_forward_int8(const float *input_8x33x28, float *logits_7) {
    memcpy(g_buf_a, input_8x33x28, 8 * 33 * 28 * sizeof(float));
    se_block_fp32(g_buf_a, 8, 33, 28,
                  w_in_se_fc2_w, w_in_se_fc2_b, 4,
                  w_in_se_fc4_w, w_in_se_fc4_b);

    conv2d_int8(g_buf_a, g_buf_sc, 8, 33, 28, 24, 1, 1, 0, q_s1_sc_w, s_s1_sc_w, w_s1_sc_b, 0);
    conv2d_int8(g_buf_a, g_buf_b,  8, 33, 28, 24, 3, 1, 1, q_s1_c0_w, s_s1_c0_w, w_s1_c0_b, 1);
    conv2d_int8(g_buf_b, g_buf_a, 24, 33, 28, 24, 3, 1, 1, q_s1_c3_w, s_s1_c3_w, w_s1_c3_b, 1);
    se_block_fp32(g_buf_a, 24, 33, 28, w_s1_se2_w, w_s1_se2_b, 6, w_s1_se4_w, w_s1_se4_b);
    for (int i = 0; i < 24 * 33 * 28; i++) g_buf_a[i] += g_buf_sc[i];

    conv2d_int8(g_buf_a, g_buf_sc, 24, 33, 28, 48, 1, 2, 0, q_s2_sc_w, s_s2_sc_w, w_s2_sc_b, 0);
    conv2d_int8(g_buf_a, g_buf_b,  24, 33, 28, 48, 3, 2, 1, q_s2_c0_w, s_s2_c0_w, w_s2_c0_b, 1);
    conv2d_int8(g_buf_b, g_buf_a,  48, 17, 28, 48, 3, 1, 1, q_s2_c3_w, s_s2_c3_w, w_s2_c3_b, 1);
    se_block_fp32(g_buf_a, 48, 17, 28, w_s2_se2_w, w_s2_se2_b, 12, w_s2_se4_w, w_s2_se4_b);
    for (int i = 0; i < 48 * 17 * 28; i++) g_buf_a[i] += g_buf_sc[i];

    conv2d_int8(g_buf_a, g_buf_sc, 48, 17, 28, 72, 1, 2, 0, q_s3_sc_w, s_s3_sc_w, w_s3_sc_b, 0);
    conv2d_int8(g_buf_a, g_buf_b,  48, 17, 28, 72, 3, 2, 1, q_s3_c0_w, s_s3_c0_w, w_s3_c0_b, 1);
    conv2d_int8(g_buf_b, g_buf_a,  72,  9, 28, 72, 3, 1, 1, q_s3_c3_w, s_s3_c3_w, w_s3_c3_b, 1);
    se_block_fp32(g_buf_a, 72, 9, 28, w_s3_se2_w, w_s3_se2_b, 18, w_s3_se4_w, w_s3_se4_b);
    for (int i = 0; i < 72 * 9 * 28; i++) g_buf_a[i] += g_buf_sc[i];

    for (int c = 0; c < 72; c++) {
        for (int t = 0; t < 28; t++) {
            float acc = 0.0f;
            for (int f = 0; f < 9; f++) acc += g_buf_a[(c * 9 + f) * 28 + t];
            g_seq[t][c] = acc / 9.0f;
        }
    }

    float h_fwd[36] = {0}, h_bwd[36] = {0};
    for (int t = 0; t < 28; t++) {
        gru_step(g_seq[t], h_fwd, 72, 36,
                 NULL, w_gru_b_ih, NULL, w_gru_b_hh,
                 q_gru_w_ih, s_gru_w_ih, q_gru_w_hh, s_gru_w_hh, 1);
        memcpy(&g_gru_out[t][0], h_fwd, 36 * sizeof(float));
    }
    for (int t = 27; t >= 0; t--) {
        gru_step(g_seq[t], h_bwd, 72, 36,
                 NULL, w_gru_b_ih_rev, NULL, w_gru_b_hh_rev,
                 q_gru_w_ih_rev, s_gru_w_ih_rev, q_gru_w_hh_rev, s_gru_w_hh_rev, 1);
        memcpy(&g_gru_out[t][36], h_bwd, 36 * sizeof(float));
    }

    float attn_e[28], max_e = -1e30f;
    for (int t = 0; t < 28; t++) {
        float h_a[32], score[1];
        linear_fp32(g_gru_out[t], h_a, 72, 32, w_attn0_w, w_attn0_b);
        for (int i = 0; i < 32; i++) h_a[i] = tanhf(h_a[i]);
        linear_fp32(h_a, score, 32, 1, w_attn2_w, w_attn2_b);
        attn_e[t] = score[0];
        if (score[0] > max_e) max_e = score[0];
    }
    float sum_exp = 0.0f;
    for (int t = 0; t < 28; t++) {
        attn_e[t] = expf(attn_e[t] - max_e);
        sum_exp += attn_e[t];
    }
    float ctx[72] = {0};
    for (int t = 0; t < 28; t++) {
        float w = attn_e[t] / sum_exp;
        for (int i = 0; i < 72; i++) ctx[i] += w * g_gru_out[t][i];
    }

    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < 72; i++) mean += ctx[i];
    mean /= 72.0f;
    for (int i = 0; i < 72; i++) {
        float d = ctx[i] - mean;
        var += d * d;
    }
    var /= 72.0f;
    float inv_sd = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < 72; i++) ctx[i] = ((ctx[i] - mean) * inv_sd) * w_cls_ln_w[i] + w_cls_ln_b[i];

    float cls_h[64];
    linear_int8(ctx, cls_h, 72, 64, q_cls1_w, s_cls1_w, w_cls1_b);
    for (int i = 0; i < 64; i++) cls_h[i] = relu6f(cls_h[i]);
    linear_int8(cls_h, logits_7, 64, 7, q_cls4_w, s_cls4_w, w_cls4_b);
}

/* ---------- Full 8-Channel Physical Feature Extraction C Implementation ---------- */

static void fft64_complex(float *re, float *im) {
    int n = 64, j = 0;
    for (int i = 0; i < n; i++) {
        if (i < j) {
            float tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr;    im[j] = ti;
        }
        int m = n >> 1;
        while (m >= 1 && j >= m) { j -= m; m >>= 1; }
        j += m;
    }
    for (int s = 1; s <= 6; s++) {
        int m = 1 << s;
        int half = m >> 1;
        float theta = -6.28318530718f / (float)m;
        float wpr = cosf(theta), wpi = sinf(theta);
        for (int k = 0; k < n; k += m) {
            float wr = 1.0f, wi = 0.0f;
            for (int jj = 0; jj < half; jj++) {
                int i1 = k + jj, i2 = i1 + half;
                float tr = wr * re[i2] - wi * im[i2];
                float ti = wr * im[i2] + wi * re[i2];
                re[i2] = re[i1] - tr; im[i2] = im[i1] - ti;
                re[i1] += tr;         im[i1] += ti;
                float nxt_r = wr * wpr - wi * wpi;
                wi = wr * wpi + wi * wpr;
                wr = nxt_r;
            }
        }
    }
}

static inline int sym_idx(int p, int len) {
    while (p < 0 || p >= len) {
        if (p < 0) p = -1 - p;
        if (p >= len) p = 2 * len - 1 - p;
    }
    return p;
}

/* db4 L3 approximation (cA3) exact symmetric-extension 1D DWT helper */
static void dwt_db4_l3_approx(const float *in, int n, float *out) {
    static const float dec_lo[8] = {
        -0.0105974018f, 0.0328830117f, 0.0308413818f, -0.1870348117f,
        -0.0279837694f, 0.6308807679f, 0.7148465706f, 0.2303778133f
    };
    static const float rec_lo[8] = {
        0.2303778133f, 0.7148465706f, 0.6308807679f, -0.0279837694f,
        -0.1870348117f, 0.0308413818f, 0.0328830117f, -0.0105974018f
    };
    memcpy(g_dwt_tmp, in, n * sizeof(float));
    int len = n;
    int n1 = (len + 7) / 2;
    for (int i = 0; i < n1; i++) {
        float acc = 0.0f;
        int idx = i * 2 + 1;
        for (int k = 0; k < 8; k++) acc += dec_lo[k] * g_dwt_tmp[sym_idx(idx - k, len)];
        g_dwt_a1[i] = acc;
    }
    int n2 = (n1 + 7) / 2;
    for (int i = 0; i < n2; i++) {
        float acc = 0.0f;
        int idx = i * 2 + 1;
        for (int k = 0; k < 8; k++) acc += dec_lo[k] * g_dwt_a1[sym_idx(idx - k, n1)];
        g_dwt_a2[i] = acc;
    }
    int n3 = (n2 + 7) / 2;
    for (int i = 0; i < n3; i++) {
        float acc = 0.0f;
        int idx = i * 2 + 1;
        for (int k = 0; k < 8; k++) acc += dec_lo[k] * g_dwt_a2[sym_idx(idx - k, n2)];
        g_dwt_a3[i] = acc;
    }
    memset(g_dwt_up2, 0, n2 * sizeof(float));
    for (int i = 0; i < n3; i++) {
        for (int k = 0; k < 8; k++) {
            int dst = 2 * i + k - 6;
            if ((unsigned)dst < (unsigned)n2) g_dwt_up2[dst] += rec_lo[k] * g_dwt_a3[i];
        }
    }
    memset(g_dwt_up1, 0, n1 * sizeof(float));
    for (int i = 0; i < n2; i++) {
        for (int k = 0; k < 8; k++) {
            int dst = 2 * i + k - 6;
            if ((unsigned)dst < (unsigned)n1) g_dwt_up1[dst] += rec_lo[k] * g_dwt_up2[i];
        }
    }
    memset(out, 0, n * sizeof(float));
    for (int i = 0; i < n1; i++) {
        for (int k = 0; k < 8; k++) {
            int dst = 2 * i + k - 6;
            if ((unsigned)dst < (unsigned)n) out[dst] += rec_lo[k] * g_dwt_up1[i];
        }
    }
}

void csi_extract_features_c(const int8_t *raw_iq_950x104, float *out_8x33x28) {
    static float hann[64];
    static int hann_init = 0;
    if (!hann_init) {
        /* Match scipy.signal.stft(window="hann", nperseg=64, scaling="spectrum"):
         * periodic Hann (dividing by 64.0) pre-scaled by 1/sum(hann) = 1/32.0 */
        for (int i = 0; i < 64; i++) hann[i] = 0.5f * (1.0f - cosf(6.28318530718f * i / 64.0f)) / 32.0f;
        hann_init = 1;
    }

    float k_denom = 0.0f;
    for (int sc = 0; sc < 52; sc++) {
        float kc = (float)sc - 25.5f;
        k_denom += kc * kc;
    }

    /* Step 1: Unwrap & linearly detrend phase across subcarriers per packet -> g_scratch.fe.ph_san (197.6 KB) */
    for (int t = 0; t < 950; t++) {
        const int8_t *row = raw_iq_950x104 + t * 104;
        float row_uw[52], mean_uw = 0.0f;
        for (int sc = 0; sc < 52; sc++) {
            float im = (float)row[sc * 2];
            float re = (float)row[sc * 2 + 1];
            float ph = atan2f(im, re);
            if (sc == 0) {
                row_uw[0] = ph;
            } else {
                float diff = ph - row_uw[sc - 1];
                while (diff >  3.14159265f) diff -= 6.28318530f;
                while (diff < -3.14159265f) diff += 6.28318530f;
                row_uw[sc] = row_uw[sc - 1] + diff;
            }
            mean_uw += row_uw[sc];
        }
        mean_uw /= 52.0f;
        float slope = 0.0f;
        for (int sc = 0; sc < 52; sc++) {
            float kc = (float)sc - 25.5f;
            slope += kc * (row_uw[sc] - mean_uw);
        }
        slope /= k_denom;
        for (int sc = 0; sc < 52; sc++) {
            float kc = (float)sc - 25.5f;
            g_scratch.fe.ph_san[t][sc] = row_uw[sc] - (slope * kc + mean_uw);
        }
    }

    memset(out_8x33x28, 0, 8 * 33 * 28 * sizeof(float));

    /* Step 2: Compute all 8 STFT channels column-by-column using static buffers */
    for (int sc = 0; sc < 52; sc++) {
        float mu_a = 0.0f, sd_a = 0.0f;
        for (int t = 0; t < 950; t++) {
            float im = (float)raw_iq_950x104[t * 104 + sc * 2];
            float re = (float)raw_iq_950x104[t * 104 + sc * 2 + 1];
            float a = sqrtf(re * re + im * im);
            g_col_amp[t] = a;
            mu_a += a;
        }
        mu_a /= 950.0f;
        for (int t = 0; t < 950; t++) {
            float d = g_col_amp[t] - mu_a;
            sd_a += d * d;
        }
        sd_a = sqrtf(sd_a / 950.0f) + 1e-8f;
        float safe_mu = (mu_a > 1e-3f) ? mu_a : 1e-3f;

        float c_mean_r = 0.0f, c_mean_i = 0.0f;
        float conj_mean_r = 0.0f, conj_mean_i = 0.0f;
        for (int t = 0; t < 950; t++) {
            g_col_amp_norm[t] = (g_col_amp[t] - mu_a) / sd_a;
            float ap = g_col_amp[t] / safe_mu;
            float ph_s = g_scratch.fe.ph_san[t][sc];
            g_col_re[t] = ap * cosf(ph_s);
            g_col_im[t] = ap * sinf(ph_s);
            c_mean_r += g_col_re[t];
            c_mean_i += g_col_im[t];

            float raw_im_v = (float)raw_iq_950x104[t * 104 + sc * 2];
            float raw_re_v = (float)raw_iq_950x104[t * 104 + sc * 2 + 1];
            float inv_r = 1.0f / (g_col_amp[t] + 1e-8f);
            float cur_r = ap * (raw_re_v * inv_r);
            float cur_i = ap * (raw_im_v * inv_r);
            if (sc > 0) {
                g_conj_re[t] = cur_r * g_prev_raw_re[t] + cur_i * g_prev_raw_im[t];
                g_conj_im[t] = cur_i * g_prev_raw_re[t] - cur_r * g_prev_raw_im[t];
                conj_mean_r += g_conj_re[t];
                conj_mean_i += g_conj_im[t];
            }
            g_prev_raw_re[t] = cur_r;
            g_prev_raw_im[t] = cur_i;
        }
        c_mean_r /= 950.0f; c_mean_i /= 950.0f;
        conj_mean_r /= 950.0f; conj_mean_i /= 950.0f;

        dwt_db4_l3_approx(g_col_amp_norm, 950, g_col_dwt);

        float fft_r[64], fft_i[64];
        for (int fr = 0; fr < 28; fr++) {
            int t0 = fr * 32;
            for (int i = 0; i < 64; i++) { fft_r[i] = g_col_amp_norm[t0 + i] * hann[i]; fft_i[i] = 0.0f; }
            fft64_complex(fft_r, fft_i);
            for (int f = 0; f < 33; f++) out_8x33x28[0 * 924 + f * 28 + fr] += sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]) / 52.0f;

            for (int i = 0; i < 64; i++) {
                int idx = t0 + i;
                float dv = (idx == 0) ? 0.0f : (g_col_amp_norm[idx] - g_col_amp_norm[idx - 1]);
                fft_r[i] = dv * hann[i]; fft_i[i] = 0.0f;
            }
            fft64_complex(fft_r, fft_i);
            for (int f = 0; f < 33; f++) out_8x33x28[1 * 924 + f * 28 + fr] += sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]) / 52.0f;

            for (int i = 0; i < 64; i++) { fft_r[i] = g_col_dwt[t0 + i] * hann[i]; fft_i[i] = 0.0f; }
            fft64_complex(fft_r, fft_i);
            for (int f = 0; f < 33; f++) out_8x33x28[2 * 924 + f * 28 + fr] += sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]) / 52.0f;

            for (int i = 0; i < 64; i++) { fft_r[i] = g_scratch.fe.ph_san[t0 + i][sc] * hann[i]; fft_i[i] = 0.0f; }
            fft64_complex(fft_r, fft_i);
            for (int f = 0; f < 33; f++) out_8x33x28[3 * 924 + f * 28 + fr] += sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]) / 52.0f;

            for (int i = 0; i < 64; i++) {
                int idx = t0 + i;
                float dp = (idx == 0) ? 0.0f : (g_scratch.fe.ph_san[idx][sc] - g_scratch.fe.ph_san[idx - 1][sc]);
                fft_r[i] = dp * hann[i]; fft_i[i] = 0.0f;
            }
            fft64_complex(fft_r, fft_i);
            for (int f = 0; f < 33; f++) out_8x33x28[4 * 924 + f * 28 + fr] += sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]) / 52.0f;

            for (int i = 0; i < 64; i++) {
                fft_r[i] = (g_col_re[t0 + i] - c_mean_r) * hann[i];
                fft_i[i] = (g_col_im[t0 + i] - c_mean_i) * hann[i];
            }
            fft64_complex(fft_r, fft_i);
            float dc = sqrtf(fft_r[0] * fft_r[0] + fft_i[0] * fft_i[0]) / 52.0f;
            out_8x33x28[5 * 924 + 0 * 28 + fr] += dc;
            out_8x33x28[6 * 924 + 0 * 28 + fr] += dc;
            for (int f = 1; f < 32; f++) {
                out_8x33x28[5 * 924 + f * 28 + fr] += sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]) / 52.0f;
                int nb = 64 - f;
                out_8x33x28[6 * 924 + f * 28 + fr] += sqrtf(fft_r[nb] * fft_r[nb] + fft_i[nb] * fft_i[nb]) / 52.0f;
            }
            float nyq = sqrtf(fft_r[32] * fft_r[32] + fft_i[32] * fft_i[32]) / 52.0f;
            out_8x33x28[5 * 924 + 32 * 28 + fr] += nyq;
            out_8x33x28[6 * 924 + 32 * 28 + fr] += nyq;

            if (sc > 0) {
                for (int i = 0; i < 64; i++) {
                    fft_r[i] = (g_conj_re[t0 + i] - conj_mean_r) * hann[i];
                    fft_i[i] = (g_conj_im[t0 + i] - conj_mean_i) * hann[i];
                }
                fft64_complex(fft_r, fft_i);
                float c_dc = sqrtf(fft_r[0] * fft_r[0] + fft_i[0] * fft_i[0]) / 51.0f;
                out_8x33x28[7 * 924 + 0 * 28 + fr] += c_dc;
                for (int f = 1; f < 32; f++) {
                    int nb = 64 - f;
                    float mp = sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]);
                    float mn = sqrtf(fft_r[nb] * fft_r[nb] + fft_i[nb] * fft_i[nb]);
                    out_8x33x28[7 * 924 + f * 28 + fr] += 0.5f * (mp + mn) / 51.0f;
                }
                float c_nyq = sqrtf(fft_r[32] * fft_r[32] + fft_i[32] * fft_i[32]) / 51.0f;
                out_8x33x28[7 * 924 + 32 * 28 + fr] += c_nyq;
            }
        }
    }

    for (int c = 0; c < 8; c++) {
        float *ch = out_8x33x28 + c * 924;
        float mu = 0.0f, sd = 0.0f;
        for (int i = 0; i < 924; i++) { ch[i] = log1pf(ch[i]); mu += ch[i]; }
        mu /= 924.0f;
        for (int i = 0; i < 924; i++) { float d = ch[i] - mu; sd += d * d; }
        sd = sqrtf(sd / 924.0f) + 1e-8f;
        for (int i = 0; i < 924; i++) ch[i] = (ch[i] - mu) / sd;
    }
}
