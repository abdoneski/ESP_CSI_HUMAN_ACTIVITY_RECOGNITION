#include "csi_opt_kernels.h"
#include "csi_net_weights.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include "esp_timer.h"
#include "esp_attr.h"
#include "esp_heap_caps.h"

static inline float relu6f(float x) {
    return x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x);
}

static inline float sigmoidf_fast(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

/* =========================================================================
 * ESP32-S3 128-bit PIE SIMD int8 dot product: 16 MACs per cycle!
 * Both `a` and `b` MUST be 16-byte aligned and padded to `n16 * 16` bytes.
 * ========================================================================= */
static inline int32_t dot_s8_pie(const int8_t *a, const int8_t *b, int n16) {
    int32_t acc;
    __asm__ volatile (
        "ee.zero.accx\n"
        "loopnez %[cnt], 1f\n"
        "ee.vld.128.ip q0, %[pa], 16\n"
        "ee.vld.128.ip q1, %[pb], 16\n"
        "ee.vmulas.s8.accx q0, q1\n"
        "1:\n"
        "rur.accx_0 %[out]\n"
        : [pa] "+r"(a), [pb] "+r"(b), [out] "=r"(acc)
        : [cnt] "r"(n16)
        : "memory"
    );
    return acc;
}

static inline int32_t dot_s8_pie_fused(const int8_t *a, const int8_t *b, int n16) {
    if (n16 <= 1) return dot_s8_pie(a, b, n16);
    int32_t acc;
    int cnt = n16 - 1;
    __asm__ volatile (
        "ee.zero.accx\n"
        "ee.vld.128.ip q0, %[pa], 16\n"
        "ee.vld.128.ip q1, %[pb], 16\n"
        "loopnez %[cnt], 1f\n"
        "ee.vmulas.s8.accx.ld.ip q0, %[pa], 16, q0, q1\n"
        "ee.vld.128.ip q1, %[pb], 16\n"
        "1:\n"
        "ee.vmulas.s8.accx q0, q1\n"
        "rur.accx_0 %[out]\n"
        : [pa] "+r"(a), [pb] "+r"(b), [out] "=r"(acc)
        : [cnt] "r"(cnt)
        : "memory"
    );
    return acc;
}

static inline int pad16(int n) { return (n + 15) & ~15; }

/* Pack [Cout, K] int8 weights into 16-byte aligned [Cout, pad16(K)] in internal DRAM or PSRAM */
static int8_t *pack_weights_16(const int8_t *src, int Cout, int K) {
    int Kp = pad16(K);
    int8_t *dst = (int8_t *)heap_caps_aligned_alloc(16, (size_t)Cout * Kp, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!dst) {
        dst = (int8_t *)heap_caps_aligned_alloc(16, (size_t)Cout * Kp, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }
    memset(dst, 0, (size_t)Cout * Kp);
    for (int co = 0; co < Cout; co++) {
        memcpy(dst + co * Kp, src + co * K, (size_t)K);
    }
    return dst;
}

/* Packed weight pointers for CSIMultimodalNet (157K) */
static int8_t *pw_s1_sc, *pw_s1_c0, *pw_s1_c3;
static int8_t *pw_s2_sc, *pw_s2_c0, *pw_s2_c3;
static int8_t *pw_s3_sc, *pw_s3_c0, *pw_s3_c3;
static int8_t *pw_gru_ih_f, *pw_gru_hh_f, *pw_gru_ih_r, *pw_gru_hh_r;
static int8_t *pw_cls1, *pw_cls4;

/* Aligned SRAM workspace buffers */
#define MAX_ACT_SIZE (48 * 17 * 28)
EXT_RAM_BSS_ATTR static float g_oa[MAX_ACT_SIZE];
EXT_RAM_BSS_ATTR static float g_ob[MAX_ACT_SIZE];
EXT_RAM_BSS_ATTR static float g_osc[MAX_ACT_SIZE];
static int8_t __attribute__((aligned(16))) g_aq[MAX_ACT_SIZE];
static int8_t __attribute__((aligned(16))) g_aq2[MAX_ACT_SIZE]; /* ReLU6 exact [0,6] static INT8 s=6/127 */
static int8_t __attribute__((aligned(16))) g_patch[72 * 9 + 16]; /* max K = 72*9 = 648 -> pad16 = 656 */
static int8_t __attribute__((aligned(16))) g_vec_q[128];

static int g_opt_inited = 0;

/* Precomputed 64-pt radix-2 FFT tables */
static uint8_t g_bitrev64[64];
static float g_tw_r[32], g_tw_i[32];
static float g_hann64[64];

void csi_opt_init(void) {
    if (g_opt_inited) return;
    pw_s1_sc = pack_weights_16(q_s1_sc_w, 24, 8);
    pw_s1_c0 = pack_weights_16(q_s1_c0_w, 24, 8 * 9);
    pw_s1_c3 = pack_weights_16(q_s1_c3_w, 24, 24 * 9);

    pw_s2_sc = pack_weights_16(q_s2_sc_w, 48, 24);
    pw_s2_c0 = pack_weights_16(q_s2_c0_w, 48, 24 * 9);
    pw_s2_c3 = pack_weights_16(q_s2_c3_w, 48, 48 * 9);

    pw_s3_sc = pack_weights_16(q_s3_sc_w, 72, 48);
    pw_s3_c0 = pack_weights_16(q_s3_c0_w, 72, 48 * 9);
    pw_s3_c3 = pack_weights_16(q_s3_c3_w, 72, 72 * 9);

    pw_gru_ih_f = pack_weights_16(q_gru_w_ih, 108, 72);
    pw_gru_hh_f = pack_weights_16(q_gru_w_hh, 108, 36);
    pw_gru_ih_r = pack_weights_16(q_gru_w_ih_rev, 108, 72);
    pw_gru_hh_r = pack_weights_16(q_gru_w_hh_rev, 108, 36);

    pw_cls1 = pack_weights_16(q_cls1_w, 64, 72);
    pw_cls4 = pack_weights_16(q_cls4_w, 7, 64);

    /* Bit-reversal & twiddle tables for 64-pt FFT */
    for (int i = 0; i < 64; i++) {
        int r = 0;
        for (int b = 0; b < 6; b++) if (i & (1 << b)) r |= (1 << (5 - b));
        g_bitrev64[i] = (uint8_t)r;
    }
    for (int k = 0; k < 32; k++) {
        float ang = -6.28318530718f * (float)k / 64.0f;
        g_tw_r[k] = cosf(ang);
        g_tw_i[k] = sinf(ang);
    }
    for (int i = 0; i < 64; i++) {
        g_hann64[i] = 0.5f * (1.0f - cosf(6.28318530718f * i / 64.0f)) / 32.0f;
    }
    g_opt_inited = 1;
}

static inline float quantize_symm_int8_opt(const float *x, int8_t *q, int n) {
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

static void se_block_opt(float *x, int C, int H, int W,
                         const float *w1, const float *b1, int mid,
                         const float *w2, const float *b2) {
    float z[72], h[24], s[72];
    int hw = H * W;
    float inv_hw = 1.0f / (float)hw;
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

/* Im2col + 128-bit PIE SIMD Conv2D (bit-exact with scalar conv2d_int8!) */
static void conv2d_int8_pie(const float *in, float *out,
                            int Cin, int H, int W,
                            int Cout, int ksize, int stride_h, int pad,
                            const int8_t *pwq, const float *w_scales, const float *b, int apply_relu6) {
    int Hout = (ksize == 1) ? ((H - 1) / stride_h + 1) : ((H + 2 * pad - ksize) / stride_h + 1);
    int Wout = W;
    int hw_in = H * W;
    int hw_out = Hout * Wout;

    float in_scale = quantize_symm_int8_opt(in, g_aq, Cin * hw_in);

    if (ksize == 1) {
        int K = Cin;
        int Kp = pad16(K);
        int n16 = Kp >> 4;
        memset(g_patch, 0, (size_t)Kp);
        for (int oh = 0; oh < Hout; oh++) {
            int ih = oh * stride_h;
            for (int ow = 0; ow < Wout; ow++) {
                int in_off = ih * W + ow;
                for (int ci = 0; ci < Cin; ci++) {
                    g_patch[ci] = g_aq[ci * hw_in + in_off];
                }
                int out_off = oh * Wout + ow;
                for (int co = 0; co < Cout; co++) {
                    int32_t acc = dot_s8_pie(g_patch, pwq + co * Kp, n16);
                    float val = (float)acc * (in_scale * w_scales[co]) + b[co];
                    out[co * hw_out + out_off] = apply_relu6 ? relu6f(val) : val;
                }
            }
        }
        return;
    }

    int K = Cin * 9;
    int Kp = pad16(K);
    int n16 = Kp >> 4;
    memset(g_patch + K, 0, (size_t)(Kp - K));

    for (int oh = 0; oh < Hout; oh++) {
        int ih0 = oh * stride_h - pad;
        for (int ow = 0; ow < Wout; ow++) {
            int iw0 = ow - pad;
            /* Pack 3x3 patch across all Cin channels into contiguous SRAM g_patch */
            int interior = (ih0 >= 0 && ih0 + 2 < H && iw0 >= 0 && iw0 + 2 < W);
            int8_t *p = g_patch;
            if (interior) {
                int base0 = ih0 * W + iw0;
                for (int ci = 0; ci < Cin; ci++) {
                    const int8_t *r0 = g_aq + ci * hw_in + base0;
                    const int8_t *r1 = r0 + W;
                    const int8_t *r2 = r1 + W;
                    p[0] = r0[0]; p[1] = r0[1]; p[2] = r0[2];
                    p[3] = r1[0]; p[4] = r1[1]; p[5] = r1[2];
                    p[6] = r2[0]; p[7] = r2[1]; p[8] = r2[2];
                    p += 9;
                }
            } else {
                for (int ci = 0; ci < Cin; ci++) {
                    const int8_t *in_ci = g_aq + ci * hw_in;
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = ih0 + kh;
                        if ((unsigned)ih < (unsigned)H) {
                            const int8_t *row = in_ci + ih * W;
                            p[0] = ((unsigned)(iw0 + 0) < (unsigned)W) ? row[iw0 + 0] : 0;
                            p[1] = ((unsigned)(iw0 + 1) < (unsigned)W) ? row[iw0 + 1] : 0;
                            p[2] = ((unsigned)(iw0 + 2) < (unsigned)W) ? row[iw0 + 2] : 0;
                        } else {
                            p[0] = 0; p[1] = 0; p[2] = 0;
                        }
                        p += 3;
                    }
                }
            }
            int out_off = oh * Wout + ow;
            for (int co = 0; co < Cout; co++) {
                int32_t acc = dot_s8_pie(g_patch, pwq + co * Kp, n16);
                float val = (float)acc * (in_scale * w_scales[co]) + b[co];
                out[co * hw_out + out_off] = apply_relu6 ? relu6f(val) : val;
            }
        }
    }
}

static void linear_int8_pie(const float *x, float *y, int in_f, int out_f,
                            const int8_t *pwq, const float *w_scales, const float *b) {
    int Kp = pad16(in_f);
    int n16 = Kp >> 4;
    memset(g_vec_q + in_f, 0, (size_t)(Kp - in_f));
    float x_scale = quantize_symm_int8_opt(x, g_vec_q, in_f);
    for (int o = 0; o < out_f; o++) {
        int32_t acc = dot_s8_pie(g_vec_q, pwq + o * Kp, n16);
        y[o] = (float)acc * (x_scale * w_scales[o]) + b[o];
    }
}

static void gru_step_pie(const float *x, float *h_prev, int in_d, int hid_d,
                         const int8_t *pw_ih, const float *s_ih, const float *b_ih,
                         const int8_t *pw_hh, const float *s_hh, const float *b_hh) {
    float ih[108], hh[108], h_new[36];
    linear_int8_pie(x, ih, in_d, 3 * hid_d, pw_ih, s_ih, b_ih);
    linear_int8_pie(h_prev, hh, hid_d, 3 * hid_d, pw_hh, s_hh, b_hh);
    for (int i = 0; i < hid_d; i++) {
        float r = sigmoidf_fast(ih[i] + hh[i]);
        float z = sigmoidf_fast(ih[hid_d + i] + hh[hid_d + i]);
        float n = tanhf(ih[2 * hid_d + i] + r * hh[2 * hid_d + i]);
        h_new[i] = (1.0f - z) * n + z * h_prev[i];
    }
    memcpy(h_prev, h_new, (size_t)hid_d * sizeof(float));
}

static float g_oseq[28][72];
static float g_ogru[28][72];

void csi_net_forward_int8_pie(const float *input_8x33x28, float *logits_7, infer_profile_t *prof) {
    int64_t t0 = esp_timer_get_time();
    memcpy(g_oa, input_8x33x28, 8 * 33 * 28 * sizeof(float));
    se_block_opt(g_oa, 8, 33, 28, w_in_se_fc2_w, w_in_se_fc2_b, 4, w_in_se_fc4_w, w_in_se_fc4_b);
    int64_t t1 = esp_timer_get_time();

    conv2d_int8_pie(g_oa, g_osc, 8, 33, 28, 24, 1, 1, 0, pw_s1_sc, s_s1_sc_w, w_s1_sc_b, 0);
    conv2d_int8_pie(g_oa, g_ob,  8, 33, 28, 24, 3, 1, 1, pw_s1_c0, s_s1_c0_w, w_s1_c0_b, 1);
    conv2d_int8_pie(g_ob, g_oa, 24, 33, 28, 24, 3, 1, 1, pw_s1_c3, s_s1_c3_w, w_s1_c3_b, 1);
    se_block_opt(g_oa, 24, 33, 28, w_s1_se2_w, w_s1_se2_b, 6, w_s1_se4_w, w_s1_se4_b);
    for (int i = 0; i < 24 * 33 * 28; i++) g_oa[i] += g_osc[i];
    int64_t t2 = esp_timer_get_time();

    conv2d_int8_pie(g_oa, g_osc, 24, 33, 28, 48, 1, 2, 0, pw_s2_sc, s_s2_sc_w, w_s2_sc_b, 0);
    conv2d_int8_pie(g_oa, g_ob,  24, 33, 28, 48, 3, 2, 1, pw_s2_c0, s_s2_c0_w, w_s2_c0_b, 1);
    conv2d_int8_pie(g_ob, g_oa,  48, 17, 28, 48, 3, 1, 1, pw_s2_c3, s_s2_c3_w, w_s2_c3_b, 1);
    se_block_opt(g_oa, 48, 17, 28, w_s2_se2_w, w_s2_se2_b, 12, w_s2_se4_w, w_s2_se4_b);
    for (int i = 0; i < 48 * 17 * 28; i++) g_oa[i] += g_osc[i];
    int64_t t3 = esp_timer_get_time();

    conv2d_int8_pie(g_oa, g_osc, 48, 17, 28, 72, 1, 2, 0, pw_s3_sc, s_s3_sc_w, w_s3_sc_b, 0);
    conv2d_int8_pie(g_oa, g_ob,  48, 17, 28, 72, 3, 2, 1, pw_s3_c0, s_s3_c0_w, w_s3_c0_b, 1);
    conv2d_int8_pie(g_ob, g_oa,  72,  9, 28, 72, 3, 1, 1, pw_s3_c3, s_s3_c3_w, w_s3_c3_b, 1);
    se_block_opt(g_oa, 72, 9, 28, w_s3_se2_w, w_s3_se2_b, 18, w_s3_se4_w, w_s3_se4_b);
    for (int i = 0; i < 72 * 9 * 28; i++) g_oa[i] += g_osc[i];
    int64_t t4 = esp_timer_get_time();

    for (int c = 0; c < 72; c++) {
        for (int t = 0; t < 28; t++) {
            float acc = 0.0f;
            for (int f = 0; f < 9; f++) acc += g_oa[(c * 9 + f) * 28 + t];
            g_oseq[t][c] = acc / 9.0f;
        }
    }
    float h_f[36] = {0}, h_r[36] = {0};
    for (int t = 0; t < 28; t++) {
        gru_step_pie(g_oseq[t], h_f, 72, 36, pw_gru_ih_f, s_gru_w_ih, w_gru_b_ih, pw_gru_hh_f, s_gru_w_hh, w_gru_b_hh);
        memcpy(&g_ogru[t][0], h_f, 36 * sizeof(float));
    }
    for (int t = 27; t >= 0; t--) {
        gru_step_pie(g_oseq[t], h_r, 72, 36, pw_gru_ih_r, s_gru_w_ih_rev, w_gru_b_ih_rev, pw_gru_hh_r, s_gru_w_hh_rev, w_gru_b_hh_rev);
        memcpy(&g_ogru[t][36], h_r, 36 * sizeof(float));
    }
    int64_t t5 = esp_timer_get_time();

    float attn_e[28], max_e = -1e30f;
    for (int t = 0; t < 28; t++) {
        float ah[32];
        for (int m = 0; m < 32; m++) {
            float acc = w_attn0_b[m];
            const float *wm = w_attn0_w + m * 72;
            for (int i = 0; i < 72; i++) acc += wm[i] * g_ogru[t][i];
            ah[m] = tanhf(acc);
        }
        float e = w_attn2_b[0];
        for (int m = 0; m < 32; m++) e += w_attn2_w[m] * ah[m];
        attn_e[t] = e;
        if (e > max_e) max_e = e;
    }
    float sum_exp = 0.0f;
    for (int t = 0; t < 28; t++) { attn_e[t] = expf(attn_e[t] - max_e); sum_exp += attn_e[t]; }
    float ctx[72] = {0};
    for (int t = 0; t < 28; t++) {
        float w = attn_e[t] / sum_exp;
        for (int i = 0; i < 72; i++) ctx[i] += w * g_ogru[t][i];
    }
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < 72; i++) mean += ctx[i];
    mean /= 72.0f;
    for (int i = 0; i < 72; i++) { float d = ctx[i] - mean; var += d * d; }
    var /= 72.0f;
    float inv_sd = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < 72; i++) ctx[i] = ((ctx[i] - mean) * inv_sd) * w_cls_ln_w[i] + w_cls_ln_b[i];

    float cls_h[64];
    linear_int8_pie(ctx, cls_h, 72, 64, pw_cls1, s_cls1_w, w_cls1_b);
    for (int i = 0; i < 64; i++) cls_h[i] = relu6f(cls_h[i]);
    linear_int8_pie(cls_h, logits_7, 64, 7, pw_cls4, s_cls4_w, w_cls4_b);
    int64_t t6 = esp_timer_get_time();

    if (prof) {
        prof->t_in_se_us = t1 - t0;
        prof->t_s1_us    = t2 - t1;
        prof->t_s2_us    = t3 - t2;
        prof->t_s3_us    = t4 - t3;
        prof->t_gru_us   = t5 - t4;
        prof->t_cls_us   = t6 - t5;
        prof->t_total_us = t6 - t0;
    }
}

/* =========================================================================
 * ReLU6-Exact Hybrid Static/Dynamic INT8 Conv2D Helpers:
 *   - Shared dynamic INT8 input between sc and c0 (skips duplicate amax/quant)
 *   - Fused Conv0 -> BN -> ReLU6 -> int8_t g_aq2 (fixed analytical s = 6/127,
 *     ZERO calibration set, ZERO clipping risk, ZERO PSRAM g_ob round-trip)
 *   - Optional fused ee.vmulas.s8.accx.ld.ip inner loop
 * ========================================================================= */
static void conv2d_pie_from_aq_core(const int8_t *aq_in, float in_scale,
                                    float *out_f32, int8_t *out_relu6_s8,
                                    int Cin, int H, int W,
                                    int Cout, int ksize, int stride_h, int pad,
                                    const int8_t *pwq, const float *w_scales, const float *b,
                                    int apply_relu6, int use_fused_pie) {
    int Hout = (ksize == 1) ? ((H - 1) / stride_h + 1) : ((H + 2 * pad - ksize) / stride_h + 1);
    int Wout = W;
    int hw_in = H * W;
    int hw_out = Hout * Wout;
    const float inv_r6 = 127.0f / 6.0f;

    /* Precompute combined float scale per output channel */
    float sc_comb[72];
    for (int co = 0; co < Cout; co++) sc_comb[co] = in_scale * w_scales[co];

    if (ksize == 1) {
        int K = Cin;
        int Kp = pad16(K);
        int n16 = Kp >> 4;
        memset(g_patch, 0, (size_t)Kp);
        for (int oh = 0; oh < Hout; oh++) {
            int ih = oh * stride_h;
            for (int ow = 0; ow < Wout; ow++) {
                int in_off = ih * W + ow;
                for (int ci = 0; ci < Cin; ci++) g_patch[ci] = aq_in[ci * hw_in + in_off];
                int out_off = oh * Wout + ow;
                for (int co = 0; co < Cout; co++) {
                    int32_t acc = use_fused_pie
                        ? dot_s8_pie_fused(g_patch, pwq + co * Kp, n16)
                        : dot_s8_pie(g_patch, pwq + co * Kp, n16);
                    float val = (float)acc * sc_comb[co] + b[co];
                    out_f32[co * hw_out + out_off] = apply_relu6 ? relu6f(val) : val;
                }
            }
        }
        return;
    }

    int K = Cin * 9;
    int Kp = pad16(K);
    int n16 = Kp >> 4;
    memset(g_patch + K, 0, (size_t)(Kp - K));

    for (int oh = 0; oh < Hout; oh++) {
        int ih0 = oh * stride_h - pad;
        for (int ow = 0; ow < Wout; ow++) {
            int iw0 = ow - pad;
            int interior = (ih0 >= 0 && ih0 + 2 < H && iw0 >= 0 && iw0 + 2 < W);
            int8_t *p = g_patch;
            if (interior) {
                int base0 = ih0 * W + iw0;
                for (int ci = 0; ci < Cin; ci++) {
                    const int8_t *r0 = aq_in + ci * hw_in + base0;
                    const int8_t *r1 = r0 + W;
                    const int8_t *r2 = r1 + W;
                    p[0] = r0[0]; p[1] = r0[1]; p[2] = r0[2];
                    p[3] = r1[0]; p[4] = r1[1]; p[5] = r1[2];
                    p[6] = r2[0]; p[7] = r2[1]; p[8] = r2[2];
                    p += 9;
                }
            } else {
                for (int ci = 0; ci < Cin; ci++) {
                    const int8_t *in_ci = aq_in + ci * hw_in;
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = ih0 + kh;
                        if ((unsigned)ih < (unsigned)H) {
                            const int8_t *row = in_ci + ih * W;
                            p[0] = ((unsigned)(iw0 + 0) < (unsigned)W) ? row[iw0 + 0] : 0;
                            p[1] = ((unsigned)(iw0 + 1) < (unsigned)W) ? row[iw0 + 1] : 0;
                            p[2] = ((unsigned)(iw0 + 2) < (unsigned)W) ? row[iw0 + 2] : 0;
                        } else {
                            p[0] = 0; p[1] = 0; p[2] = 0;
                        }
                        p += 3;
                    }
                }
            }
            int out_off = oh * Wout + ow;
            if (out_relu6_s8) {
                for (int co = 0; co < Cout; co++) {
                    int32_t acc = use_fused_pie
                        ? dot_s8_pie_fused(g_patch, pwq + co * Kp, n16)
                        : dot_s8_pie(g_patch, pwq + co * Kp, n16);
                    float val = (float)acc * sc_comb[co] + b[co];
                    int q = (int)(val * inv_r6 + 0.5f);
                    if (q < 0) q = 0;
                    if (q > 127) q = 127;
                    out_relu6_s8[co * hw_out + out_off] = (int8_t)q;
                }
            } else {
                for (int co = 0; co < Cout; co++) {
                    int32_t acc = use_fused_pie
                        ? dot_s8_pie_fused(g_patch, pwq + co * Kp, n16)
                        : dot_s8_pie(g_patch, pwq + co * Kp, n16);
                    float val = (float)acc * sc_comb[co] + b[co];
                    out_f32[co * hw_out + out_off] = apply_relu6 ? relu6f(val) : val;
                }
            }
        }
    }
}

void csi_net_forward_int8_pie_hybrid(const float *input_8x33x28, float *logits_7, infer_profile_t *prof, int use_fused_pie) {
    const float r6_scale = 6.0f / 127.0f;
    int64_t t0 = esp_timer_get_time();
    memcpy(g_oa, input_8x33x28, 8 * 33 * 28 * sizeof(float));
    se_block_opt(g_oa, 8, 33, 28, w_in_se_fc2_w, w_in_se_fc2_b, 4, w_in_se_fc4_w, w_in_se_fc4_b);
    int64_t t1 = esp_timer_get_time();

    /* Stage 1: quantize input ONCE -> share between sc and c0; c0 writes static INT8 s=6/127 to g_aq2 */
    float s1_in = quantize_symm_int8_opt(g_oa, g_aq, 8 * 33 * 28);
    conv2d_pie_from_aq_core(g_aq, s1_in, g_osc, NULL, 8, 33, 28, 24, 1, 1, 0, pw_s1_sc, s_s1_sc_w, w_s1_sc_b, 0, use_fused_pie);
    conv2d_pie_from_aq_core(g_aq, s1_in, NULL, g_aq2,  8, 33, 28, 24, 3, 1, 1, pw_s1_c0, s_s1_c0_w, w_s1_c0_b, 1, use_fused_pie);
    conv2d_pie_from_aq_core(g_aq2, r6_scale, g_oa, NULL, 24, 33, 28, 24, 3, 1, 1, pw_s1_c3, s_s1_c3_w, w_s1_c3_b, 1, use_fused_pie);
    se_block_opt(g_oa, 24, 33, 28, w_s1_se2_w, w_s1_se2_b, 6, w_s1_se4_w, w_s1_se4_b);
    for (int i = 0; i < 24 * 33 * 28; i++) g_oa[i] += g_osc[i];
    int64_t t2 = esp_timer_get_time();

    /* Stage 2 */
    float s2_in = quantize_symm_int8_opt(g_oa, g_aq, 24 * 33 * 28);
    conv2d_pie_from_aq_core(g_aq, s2_in, g_osc, NULL, 24, 33, 28, 48, 1, 2, 0, pw_s2_sc, s_s2_sc_w, w_s2_sc_b, 0, use_fused_pie);
    conv2d_pie_from_aq_core(g_aq, s2_in, NULL, g_aq2,  24, 33, 28, 48, 3, 2, 1, pw_s2_c0, s_s2_c0_w, w_s2_c0_b, 1, use_fused_pie);
    conv2d_pie_from_aq_core(g_aq2, r6_scale, g_oa, NULL, 48, 17, 28, 48, 3, 1, 1, pw_s2_c3, s_s2_c3_w, w_s2_c3_b, 1, use_fused_pie);
    se_block_opt(g_oa, 48, 17, 28, w_s2_se2_w, w_s2_se2_b, 12, w_s2_se4_w, w_s2_se4_b);
    for (int i = 0; i < 48 * 17 * 28; i++) g_oa[i] += g_osc[i];
    int64_t t3 = esp_timer_get_time();

    /* Stage 3 */
    float s3_in = quantize_symm_int8_opt(g_oa, g_aq, 48 * 17 * 28);
    conv2d_pie_from_aq_core(g_aq, s3_in, g_osc, NULL, 48, 17, 28, 72, 1, 2, 0, pw_s3_sc, s_s3_sc_w, w_s3_sc_b, 0, use_fused_pie);
    conv2d_pie_from_aq_core(g_aq, s3_in, NULL, g_aq2,  48, 17, 28, 72, 3, 2, 1, pw_s3_c0, s_s3_c0_w, w_s3_c0_b, 1, use_fused_pie);
    conv2d_pie_from_aq_core(g_aq2, r6_scale, g_oa, NULL, 72, 9, 28, 72, 3, 1, 1, pw_s3_c3, s_s3_c3_w, w_s3_c3_b, 1, use_fused_pie);
    se_block_opt(g_oa, 72, 9, 28, w_s3_se2_w, w_s3_se2_b, 18, w_s3_se4_w, w_s3_se4_b);
    for (int i = 0; i < 72 * 9 * 28; i++) g_oa[i] += g_osc[i];
    int64_t t4 = esp_timer_get_time();

    for (int c = 0; c < 72; c++) {
        for (int t = 0; t < 28; t++) {
            float acc = 0.0f;
            for (int f = 0; f < 9; f++) acc += g_oa[(c * 9 + f) * 28 + t];
            g_oseq[t][c] = acc / 9.0f;
        }
    }
    float h_f[36] = {0}, h_r[36] = {0};
    for (int t = 0; t < 28; t++) {
        gru_step_pie(g_oseq[t], h_f, 72, 36, pw_gru_ih_f, s_gru_w_ih, w_gru_b_ih, pw_gru_hh_f, s_gru_w_hh, w_gru_b_hh);
        memcpy(&g_ogru[t][0], h_f, 36 * sizeof(float));
    }
    for (int t = 27; t >= 0; t--) {
        gru_step_pie(g_oseq[t], h_r, 72, 36, pw_gru_ih_r, s_gru_w_ih_rev, w_gru_b_ih_rev, pw_gru_hh_r, s_gru_w_hh_rev, w_gru_b_hh_rev);
        memcpy(&g_ogru[t][36], h_r, 36 * sizeof(float));
    }
    int64_t t5 = esp_timer_get_time();

    float attn_e[28], max_e = -1e30f;
    for (int t = 0; t < 28; t++) {
        float ah[32];
        for (int m = 0; m < 32; m++) {
            float acc = w_attn0_b[m];
            const float *wm = w_attn0_w + m * 72;
            for (int i = 0; i < 72; i++) acc += wm[i] * g_ogru[t][i];
            ah[m] = tanhf(acc);
        }
        float e = w_attn2_b[0];
        for (int m = 0; m < 32; m++) e += w_attn2_w[m] * ah[m];
        attn_e[t] = e;
        if (e > max_e) max_e = e;
    }
    float sum_exp = 0.0f;
    for (int t = 0; t < 28; t++) { attn_e[t] = expf(attn_e[t] - max_e); sum_exp += attn_e[t]; }
    float ctx[72] = {0};
    for (int t = 0; t < 28; t++) {
        float w = attn_e[t] / sum_exp;
        for (int i = 0; i < 72; i++) ctx[i] += w * g_ogru[t][i];
    }
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < 72; i++) mean += ctx[i];
    mean /= 72.0f;
    for (int i = 0; i < 72; i++) { float d = ctx[i] - mean; var += d * d; }
    var /= 72.0f;
    float inv_sd = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < 72; i++) ctx[i] = ((ctx[i] - mean) * inv_sd) * w_cls_ln_w[i] + w_cls_ln_b[i];

    float cls_h[64];
    linear_int8_pie(ctx, cls_h, 72, 64, pw_cls1, s_cls1_w, w_cls1_b);
    for (int i = 0; i < 64; i++) cls_h[i] = relu6f(cls_h[i]);
    linear_int8_pie(cls_h, logits_7, 64, 7, pw_cls4, s_cls4_w, w_cls4_b);
    int64_t t6 = esp_timer_get_time();

    if (prof) {
        prof->t_in_se_us = t1 - t0;
        prof->t_s1_us    = t2 - t1;
        prof->t_s2_us    = t3 - t2;
        prof->t_s3_us    = t4 - t3;
        prof->t_gru_us   = t5 - t4;
        prof->t_cls_us   = t6 - t5;
        prof->t_total_us = t6 - t0;
    }
}

/* =========================================================================
 * Optimized Feature Extraction: Precomputed-twiddle radix-2 FFT + 2-in-1 real FFT
 * ========================================================================= */
static inline void fft64_opt(float *re, float *im) {
    /* Bit-reversal via LUT */
    for (int i = 0; i < 64; i++) {
        int j = g_bitrev64[i];
        if (i < j) {
            float tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr;    im[j] = ti;
        }
    }
    /* Stage 1 (m=2, half=1, twiddle=1) */
    for (int k = 0; k < 64; k += 2) {
        float tr = re[k + 1], ti = im[k + 1];
        re[k + 1] = re[k] - tr; im[k + 1] = im[k] - ti;
        re[k] += tr;            im[k] += ti;
    }
    /* Stages 2..6 using precomputed twiddle LUT */
    for (int s = 2; s <= 6; s++) {
        int m = 1 << s;
        int half = m >> 1;
        int step = 64 >> s;
        for (int k = 0; k < 64; k += m) {
            int tw_idx = 0;
            for (int jj = 0; jj < half; jj++, tw_idx += step) {
                float wr = g_tw_r[tw_idx], wi = g_tw_i[tw_idx];
                int i1 = k + jj, i2 = i1 + half;
                float tr = wr * re[i2] - wi * im[i2];
                float ti = wr * im[i2] + wi * re[i2];
                re[i2] = re[i1] - tr; im[i2] = im[i1] - ti;
                re[i1] += tr;         im[i1] += ti;
            }
        }
    }
}

static inline int sym_idx_opt(int p, int len) {
    if (p < 0) return -1 - p;
    if (p >= len) return 2 * len - 1 - p;
    return p;
}

EXT_RAM_BSS_ATTR static float g_ofe_ph[950][52];
static float g_ofe_amp[950], g_ofe_an[950], g_ofe_dwt[950];
static float g_ofe_re[950], g_ofe_im[950], g_ofe_pr[950], g_ofe_pi[950], g_ofe_cr[950], g_ofe_ci[950];
static float g_od_a1[480], g_od_a2[245], g_od_a3[128], g_od_u2[256], g_od_u1[512];

static void dwt_db4_l3_opt(const float *in, int n, float *out) {
    static const float dec_lo[8] = {
        -0.0105974018f, 0.0328830117f, 0.0308413818f, -0.1870348117f,
        -0.0279837694f, 0.6308807679f, 0.7148465706f, 0.2303778133f
    };
    static const float rec_lo[8] = {
        0.2303778133f, 0.7148465706f, 0.6308807679f, -0.0279837694f,
        -0.1870348117f, 0.0308413818f, 0.0328830117f, -0.0105974018f
    };
    int n1 = (n + 7) / 2;
    for (int i = 0; i < n1; i++) {
        float acc = 0.0f;
        int idx = i * 2 + 1;
        for (int k = 0; k < 8; k++) acc += dec_lo[k] * in[sym_idx_opt(idx - k, n)];
        g_od_a1[i] = acc;
    }
    int n2 = (n1 + 7) / 2;
    for (int i = 0; i < n2; i++) {
        float acc = 0.0f;
        int idx = i * 2 + 1;
        for (int k = 0; k < 8; k++) acc += dec_lo[k] * g_od_a1[sym_idx_opt(idx - k, n1)];
        g_od_a2[i] = acc;
    }
    int n3 = (n2 + 7) / 2;
    for (int i = 0; i < n3; i++) {
        float acc = 0.0f;
        int idx = i * 2 + 1;
        for (int k = 0; k < 8; k++) acc += dec_lo[k] * g_od_a2[sym_idx_opt(idx - k, n2)];
        g_od_a3[i] = acc;
    }
    memset(g_od_u2, 0, (size_t)n2 * sizeof(float));
    for (int i = 0; i < n3; i++) {
        float v = g_od_a3[i];
        for (int k = 0; k < 8; k++) {
            int dst = 2 * i + k - 6;
            if ((unsigned)dst < (unsigned)n2) g_od_u2[dst] += rec_lo[k] * v;
        }
    }
    memset(g_od_u1, 0, (size_t)n1 * sizeof(float));
    for (int i = 0; i < n2; i++) {
        float v = g_od_u2[i];
        for (int k = 0; k < 8; k++) {
            int dst = 2 * i + k - 6;
            if ((unsigned)dst < (unsigned)n1) g_od_u1[dst] += rec_lo[k] * v;
        }
    }
    memset(out, 0, (size_t)n * sizeof(float));
    for (int i = 0; i < n1; i++) {
        float v = g_od_u1[i];
        for (int k = 0; k < 8; k++) {
            int dst = 2 * i + k - 6;
            if ((unsigned)dst < (unsigned)n) out[dst] += rec_lo[k] * v;
        }
    }
}

void csi_extract_features_opt(const int8_t *raw_iq_950x104, float *out_8x33x28, fe_profile_t *prof) {
    int64_t t_start = esp_timer_get_time();
    int64_t acc_amp = 0, acc_dwt = 0, acc_fft = 0;

    const float inv_k_denom = 1.0f / 11713.0f; /* sum_{sc=0..51} (sc - 25.5)^2 = 11713.0 */
    for (int t = 0; t < 950; t++) {
        const int8_t *row = raw_iq_950x104 + t * 104;
        float row_uw[52], mean_uw = 0.0f;
        for (int sc = 0; sc < 52; sc++) {
            float ph = atan2f((float)row[sc * 2], (float)row[sc * 2 + 1]);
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
        mean_uw *= (1.0f / 52.0f);
        float slope = 0.0f;
        for (int sc = 0; sc < 52; sc++) slope += ((float)sc - 25.5f) * (row_uw[sc] - mean_uw);
        slope *= inv_k_denom;
        for (int sc = 0; sc < 52; sc++) g_ofe_ph[t][sc] = row_uw[sc] - (slope * ((float)sc - 25.5f) + mean_uw);
    }
    int64_t t_after_phase = esp_timer_get_time();

    memset(out_8x33x28, 0, 8 * 33 * 28 * sizeof(float));

    for (int sc = 0; sc < 52; sc++) {
        int64_t ta0 = esp_timer_get_time();
        float mu_a = 0.0f, sd_a = 0.0f;
        for (int t = 0; t < 950; t++) {
            float im = (float)raw_iq_950x104[t * 104 + sc * 2];
            float re = (float)raw_iq_950x104[t * 104 + sc * 2 + 1];
            float a = sqrtf(re * re + im * im);
            g_ofe_amp[t] = a;
            mu_a += a;
        }
        mu_a *= (1.0f / 950.0f);
        for (int t = 0; t < 950; t++) { float d = g_ofe_amp[t] - mu_a; sd_a += d * d; }
        float inv_sd_a = 1.0f / (sqrtf(sd_a * (1.0f / 950.0f)) + 1e-8f);
        float inv_safe_mu = 1.0f / ((mu_a > 1e-3f) ? mu_a : 1e-3f);

        float cmr = 0.0f, cmi = 0.0f, jmr = 0.0f, jmi = 0.0f;
        for (int t = 0; t < 950; t++) {
            g_ofe_an[t] = (g_ofe_amp[t] - mu_a) * inv_sd_a;
            float ap = g_ofe_amp[t] * inv_safe_mu;
            float ph_s = g_ofe_ph[t][sc];
            g_ofe_re[t] = ap * cosf(ph_s);
            g_ofe_im[t] = ap * sinf(ph_s);
            cmr += g_ofe_re[t]; cmi += g_ofe_im[t];

            float raw_im_v = (float)raw_iq_950x104[t * 104 + sc * 2];
            float raw_re_v = (float)raw_iq_950x104[t * 104 + sc * 2 + 1];
            float inv_r = ap / (g_ofe_amp[t] + 1e-8f);
            float cur_r = raw_re_v * inv_r;
            float cur_i = raw_im_v * inv_r;
            if (sc > 0) {
                g_ofe_cr[t] = cur_r * g_ofe_pr[t] + cur_i * g_ofe_pi[t];
                g_ofe_ci[t] = cur_i * g_ofe_pr[t] - cur_r * g_ofe_pi[t];
                jmr += g_ofe_cr[t]; jmi += g_ofe_ci[t];
            }
            g_ofe_pr[t] = cur_r; g_ofe_pi[t] = cur_i;
        }
        cmr *= (1.0f / 950.0f); cmi *= (1.0f / 950.0f);
        jmr *= (1.0f / 950.0f); jmi *= (1.0f / 950.0f);
        int64_t ta1 = esp_timer_get_time();
        acc_amp += (ta1 - ta0);

        dwt_db4_l3_opt(g_ofe_an, 950, g_ofe_dwt);
        int64_t td1 = esp_timer_get_time();
        acc_dwt += (td1 - ta1);

        float fft_r[64], fft_i[64];
        const float inv52 = 1.0f / 52.0f;
        const float inv51 = 1.0f / 51.0f;
        for (int fr = 0; fr < 28; fr++) {
            int t0 = fr * 32;
            /* 1. Paired real 2-in-1 FFT: Ch0 (amp_norm) in Re, Ch1 (diff amp_norm) in Im */
            for (int k = 0; k < 64; k++) {
                int idx = t0 + k;
                float w = g_hann64[k];
                float dv = (idx == 0) ? 0.0f : (g_ofe_an[idx] - g_ofe_an[idx - 1]);
                fft_r[k] = g_ofe_an[idx] * w;
                fft_i[k] = dv * w;
            }
            fft64_opt(fft_r, fft_i);
            for (int f = 0; f < 33; f++) {
                int fm = (f == 0) ? 0 : (64 - f);
                float ar = 0.5f * (fft_r[f] + fft_r[fm]);
                float ai = 0.5f * (fft_i[f] - fft_i[fm]);
                float dr = 0.5f * (fft_i[f] + fft_i[fm]);
                float di = 0.5f * (fft_r[fm] - fft_r[f]);
                int idx = f * 28 + fr;
                out_8x33x28[0 * 924 + idx] += sqrtf(ar * ar + ai * ai) * inv52;
                out_8x33x28[1 * 924 + idx] += sqrtf(dr * dr + di * di) * inv52;
            }

            /* 2. Paired real 2-in-1 FFT: Ch2 (dwt) in Re, Ch3 (ph_san) in Im */
            for (int k = 0; k < 64; k++) {
                float w = g_hann64[k];
                fft_r[k] = g_ofe_dwt[t0 + k] * w;
                fft_i[k] = g_ofe_ph[t0 + k][sc] * w;
            }
            fft64_opt(fft_r, fft_i);
            for (int f = 0; f < 33; f++) {
                int fm = (f == 0) ? 0 : (64 - f);
                float ar = 0.5f * (fft_r[f] + fft_r[fm]);
                float ai = 0.5f * (fft_i[f] - fft_i[fm]);
                float dr = 0.5f * (fft_i[f] + fft_i[fm]);
                float di = 0.5f * (fft_r[fm] - fft_r[f]);
                int idx = f * 28 + fr;
                out_8x33x28[2 * 924 + idx] += sqrtf(ar * ar + ai * ai) * inv52;
                out_8x33x28[3 * 924 + idx] += sqrtf(dr * dr + di * di) * inv52;
            }

            /* 3. Real FFT: Ch4 (diff ph_san) */
            for (int k = 0; k < 64; k++) {
                int idx = t0 + k;
                float dp = (idx == 0) ? 0.0f : (g_ofe_ph[idx][sc] - g_ofe_ph[idx - 1][sc]);
                fft_r[k] = dp * g_hann64[k];
                fft_i[k] = 0.0f;
            }
            fft64_opt(fft_r, fft_i);
            for (int f = 0; f < 33; f++) {
                out_8x33x28[4 * 924 + f * 28 + fr] += sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]) * inv52;
            }

            /* 4. Complex FFT: Ch5 (Doppler +) and Ch6 (Doppler -) */
            for (int k = 0; k < 64; k++) {
                float w = g_hann64[k];
                fft_r[k] = (g_ofe_re[t0 + k] - cmr) * w;
                fft_i[k] = (g_ofe_im[t0 + k] - cmi) * w;
            }
            fft64_opt(fft_r, fft_i);
            float dc = sqrtf(fft_r[0] * fft_r[0] + fft_i[0] * fft_i[0]) * inv52;
            out_8x33x28[5 * 924 + 0 * 28 + fr] += dc;
            out_8x33x28[6 * 924 + 0 * 28 + fr] += dc;
            for (int f = 1; f < 32; f++) {
                int nb = 64 - f;
                out_8x33x28[5 * 924 + f * 28 + fr] += sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]) * inv52;
                out_8x33x28[6 * 924 + f * 28 + fr] += sqrtf(fft_r[nb] * fft_r[nb] + fft_i[nb] * fft_i[nb]) * inv52;
            }
            float nyq = sqrtf(fft_r[32] * fft_r[32] + fft_i[32] * fft_i[32]) * inv52;
            out_8x33x28[5 * 924 + 32 * 28 + fr] += nyq;
            out_8x33x28[6 * 924 + 32 * 28 + fr] += nyq;

            /* 5. Complex FFT: Ch7 (Conjugate Cross-Product) */
            if (sc > 0) {
                for (int k = 0; k < 64; k++) {
                    float w = g_hann64[k];
                    fft_r[k] = (g_ofe_cr[t0 + k] - jmr) * w;
                    fft_i[k] = (g_ofe_ci[t0 + k] - jmi) * w;
                }
                fft64_opt(fft_r, fft_i);
                float c_dc = sqrtf(fft_r[0] * fft_r[0] + fft_i[0] * fft_i[0]) * inv51;
                out_8x33x28[7 * 924 + 0 * 28 + fr] += c_dc;
                for (int f = 1; f < 32; f++) {
                    int nb = 64 - f;
                    float mp = sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]);
                    float mn = sqrtf(fft_r[nb] * fft_r[nb] + fft_i[nb] * fft_i[nb]);
                    out_8x33x28[7 * 924 + f * 28 + fr] += 0.5f * (mp + mn) * inv51;
                }
                float c_nyq = sqrtf(fft_r[32] * fft_r[32] + fft_i[32] * fft_i[32]) * inv51;
                out_8x33x28[7 * 924 + 32 * 28 + fr] += c_nyq;
            }
        }
        int64_t tf1 = esp_timer_get_time();
        acc_fft += (tf1 - td1);
    }

    for (int ch = 0; ch < 8; ch++) {
        float *p = out_8x33x28 + ch * 924;
        float m = 0.0f, s = 0.0f;
        for (int i = 0; i < 924; i++) { p[i] = log1pf(p[i]); m += p[i]; }
        m *= (1.0f / 924.0f);
        for (int i = 0; i < 924; i++) { float d = p[i] - m; s += d * d; }
        float inv_s = 1.0f / (sqrtf(s * (1.0f / 924.0f)) + 1e-8f);
        for (int i = 0; i < 924; i++) p[i] = (p[i] - m) * inv_s;
    }
    int64_t t_end = esp_timer_get_time();
    if (prof) {
        prof->t_phase_us    = t_after_phase - t_start;
        prof->t_amp_conj_us = acc_amp;
        prof->t_dwt_us      = acc_dwt;
        prof->t_fft_us      = acc_fft;
        prof->t_total_us    = t_end - t_start;
    }
}

/* =========================================================================
 * Incremental Ring-Buffer 8-Ch Feature Extractor (32-packet STFT hop)
 *   Updates running packet statistics in O(hop), runs localized 128-pt db4
 *   DWT, and computes 5 paired-real 64-pt FFTs ONLY for the 1 newest frame.
 * ========================================================================= */
EXT_RAM_BSS_ATTR static float g_rb_ph[950][52];
EXT_RAM_BSS_ATTR static float g_rb_amp[950][52];
EXT_RAM_BSS_ATTR static float g_rb_sre[950][52];  /* amp * cos(ph_san) */
EXT_RAM_BSS_ATTR static float g_rb_sim[950][52];  /* amp * sin(ph_san) */
EXT_RAM_BSS_ATTR static float g_rb_ur[950][52];   /* raw_re * amp / (amp + 1e-8) */
EXT_RAM_BSS_ATTR static float g_rb_ui[950][52];   /* raw_im * amp / (amp + 1e-8) */
EXT_RAM_BSS_ATTR static float g_rb_da[950][52];   /* incremental amp diff per slot */
EXT_RAM_BSS_ATTR static float g_rb_dp[950][52];   /* incremental wrapped adj-phase diff (zero extra atan2f) */
EXT_RAM_BSS_ATTR static float g_rb_sc_mag[28][52][8][33];   /* 1.54 MB PSRAM: raw unnormalized per-SC magnitudes */
EXT_RAM_BSS_ATTR static float g_rb_dc[28][52][10][2];      /* 116 KB PSRAM: sparse Hann DFT leakage bins (re, im) */
/* g_rb_dc slots: 0,1=Ch0(f=0,1); 2,3=Ch2(f=0,1); 4,5,6=Ch5/6(f=0,1,63); 7,8,9=Ch7(f=0,1,63) */

static double g_rb_sum_a[52], g_rb_sum_a2[52];
static double g_rb_sum_da[52], g_rb_sum_da2[52];
static double g_rb_sum_dp[52], g_rb_sum_dp2[52];
static double g_rb_sum_sre[52], g_rb_sum_sim[52];
static double g_rb_sum_cr[52], g_rb_sum_ci[52];
static float  g_rb_blk_max[30][52];   /* 30 blocks x 32 pkts >= 950 for O(30) max_a scan */
static int    g_rb_has_prev = 0;
static float  g_rb_prev_a[52];
static float  g_rb_dwt_buf[128], g_rb_an_buf[128];
static int    g_rb_pkt_head = 0;   /* oldest packet slot in [0..949] */
static int    g_rb_frm_head = 0;   /* oldest frame slot in [0..27] */

static inline void rb_ingest_packet(int slot, const int8_t *row, int sign_add) {
    /* First pass: phase unwrap + OLS slope only when adding */
    if (sign_add > 0) {
        const float inv_k_denom = 1.0f / 11713.0f;
        float row_uw[52], row_dp[52], mean_uw = 0.0f;
        row_dp[0] = 0.0f;
        for (int sc = 0; sc < 52; sc++) {
            float ph = atan2f((float)row[sc * 2], (float)row[sc * 2 + 1]);
            if (sc == 0) {
                row_uw[0] = ph;
            } else {
                float diff = ph - row_uw[sc - 1];
                while (diff >  3.14159265f) diff -= 6.28318530f;
                while (diff < -3.14159265f) diff += 6.28318530f;
                row_uw[sc] = row_uw[sc - 1] + diff;
                row_dp[sc] = diff;   /* reuse wrapped adj-phase diff directly */
            }
            mean_uw += row_uw[sc];
        }
        mean_uw *= (1.0f / 52.0f);
        float slope = 0.0f;
        for (int sc = 0; sc < 52; sc++) slope += ((float)sc - 25.5f) * (row_uw[sc] - mean_uw);
        slope *= inv_k_denom;
        int blk = slot >> 5;   /* 32-pkt block index in [0..29] */
        for (int sc = 0; sc < 52; sc++) {
            float im = (float)row[sc * 2];
            float re = (float)row[sc * 2 + 1];
            float a = sqrtf(re * re + im * im);
            float da = g_rb_has_prev ? (a - g_rb_prev_a[sc]) : 0.0f;
            float dp = row_dp[sc];
            float phs = row_uw[sc] - (slope * ((float)sc - 25.5f) + mean_uw);
            float sre = a * cosf(phs);
            float sim = a * sinf(phs);
            float scale_u = a / (a + 1e-8f);
            float ur = re * scale_u;
            float ui = im * scale_u;

            g_rb_ph[slot][sc]  = phs;
            g_rb_amp[slot][sc] = a;
            g_rb_da[slot][sc]  = da;
            g_rb_dp[slot][sc]  = dp;
            g_rb_sre[slot][sc] = sre;
            g_rb_sim[slot][sc] = sim;
            g_rb_ur[slot][sc]  = ur;
            g_rb_ui[slot][sc]  = ui;
            g_rb_prev_a[sc]    = a;
            if (a > g_rb_blk_max[blk][sc]) g_rb_blk_max[blk][sc] = a;

            g_rb_sum_a[sc]   += (double)a;
            g_rb_sum_a2[sc]  += (double)a * (double)a;
            g_rb_sum_da[sc]  += (double)da;
            g_rb_sum_da2[sc] += (double)da * (double)da;
            g_rb_sum_dp[sc]  += (double)dp;
            g_rb_sum_dp2[sc] += (double)dp * (double)dp;
            g_rb_sum_sre[sc] += (double)sre;
            g_rb_sum_sim[sc] += (double)sim;
            if (sc > 0) {
                float pur = g_rb_ur[slot][sc - 1], pui = g_rb_ui[slot][sc - 1];
                g_rb_sum_cr[sc] += (double)(ur * pur + ui * pui);
                g_rb_sum_ci[sc] += (double)(ui * pur - ur * pui);
            }
        }
        g_rb_has_prev = 1;
    } else {
        int blk = slot >> 5;
        if ((slot & 31) == 0) {
            /* Starting to overwrite this 32-packet block; clear its tracked max */
            for (int sc = 0; sc < 52; sc++) g_rb_blk_max[blk][sc] = 0.0f;
        }
        for (int sc = 0; sc < 52; sc++) {
            double a  = (double)g_rb_amp[slot][sc];
            double da = (double)g_rb_da[slot][sc];
            double dp = (double)g_rb_dp[slot][sc];
            g_rb_sum_a[sc]   -= a;
            g_rb_sum_a2[sc]  -= a * a;
            g_rb_sum_da[sc]  -= da;
            g_rb_sum_da2[sc] -= da * da;
            g_rb_sum_dp[sc]  -= dp;
            g_rb_sum_dp2[sc] -= dp * dp;
            g_rb_sum_sre[sc] -= (double)g_rb_sre[slot][sc];
            g_rb_sum_sim[sc] -= (double)g_rb_sim[slot][sc];
            if (sc > 0) {
                float ur = g_rb_ur[slot][sc], ui = g_rb_ui[slot][sc];
                float pur = g_rb_ur[slot][sc - 1], pui = g_rb_ui[slot][sc - 1];
                g_rb_sum_cr[sc] -= (double)(ur * pur + ui * pui);
                g_rb_sum_ci[sc] -= (double)(ui * pur - ur * pui);
            }
        }
    }
}

static void rb_assemble_and_norm(const uint8_t *sel_sc, int K, float *out_8x33x28) {
    /* Exact 3-tap Sparse Hann DFT correction: W(0)=+1, W(1)=W(63)=-0.5, W(f)=0 for f in [2..62] */
    float mu_a[52], inv_sd_a[52], inv_safe_mu[52];
    float msre[52], msim[52], mcr[52], mci[52];
    for (int sc = 0; sc < 52; sc++) {
        float ma = (float)(g_rb_sum_a[sc] / 950.0);
        float va = (float)(g_rb_sum_a2[sc] / 950.0) - ma * ma;
        if (va < 0.0f) va = 0.0f;
        mu_a[sc] = ma;
        inv_sd_a[sc] = 1.0f / (sqrtf(va) + 1e-8f);
        inv_safe_mu[sc] = 1.0f / ((ma > 1e-3f) ? ma : 1e-3f);
        msre[sc] = (float)(g_rb_sum_sre[sc] / 950.0);
        msim[sc] = (float)(g_rb_sum_sim[sc] / 950.0);
        mcr[sc]  = (float)(g_rb_sum_cr[sc] / 950.0);
        mci[sc]  = (float)(g_rb_sum_ci[sc] / 950.0);
    }

    const int use_full = (sel_sc == NULL);
    const int n_sc = use_full ? 52 : K;
    const float invK = 1.0f / (float)n_sc;
    const float invK7 = use_full ? (1.0f / 51.0f) : invK;

    for (int ch = 0; ch < 8; ch++) memset(out_8x33x28 + ch * 924, 0, 924 * sizeof(float));

    for (int fr = 0; fr < 28; fr++) {
        int fslot = g_rb_frm_head + fr;
        if (fslot >= 28) fslot -= 28;
        for (int si = 0; si < n_sc; si++) {
            int sc = use_full ? si : (int)sel_sc[si];
            float ma = mu_a[sc];
            float isa = inv_sd_a[sc];
            float imu = inv_safe_mu[sc];
            float sr = msre[sc], sim_m = msim[sc];

            const float *m0 = g_rb_sc_mag[fslot][sc][0];
            const float *m1 = g_rb_sc_mag[fslot][sc][1];
            const float *m2 = g_rb_sc_mag[fslot][sc][2];
            const float *m3 = g_rb_sc_mag[fslot][sc][3];
            const float *m4 = g_rb_sc_mag[fslot][sc][4];
            const float *m5 = g_rb_sc_mag[fslot][sc][5];
            const float *m6 = g_rb_sc_mag[fslot][sc][6];
            const float (*dc)[2] = g_rb_dc[fslot][sc];

            float s0 = isa * invK;
            float s5 = imu * invK;

            /* Ch0 (raw_amp - mu_a) * inv_sd_a */
            {
                float r0 = dc[0][0] - ma, i0 = dc[0][1];
                float r1 = dc[1][0] + 0.5f * ma, i1 = dc[1][1];
                out_8x33x28[0 * 924 + 0 * 28 + fr] += sqrtf(r0 * r0 + i0 * i0) * s0;
                out_8x33x28[0 * 924 + 1 * 28 + fr] += sqrtf(r1 * r1 + i1 * i1) * s0;
                for (int f = 2; f < 33; f++) out_8x33x28[0 * 924 + f * 28 + fr] += m0[f] * s0;
            }
            /* Ch1 (diff raw_amp) * inv_sd_a */
            for (int f = 0; f < 33; f++) out_8x33x28[1 * 924 + f * 28 + fr] += m1[f] * s0;

            /* Ch2 (dwt(raw_amp) - mu_a) * inv_sd_a */
            {
                float r0 = dc[2][0] - ma, i0 = dc[2][1];
                float r1 = dc[3][0] + 0.5f * ma, i1 = dc[3][1];
                out_8x33x28[2 * 924 + 0 * 28 + fr] += sqrtf(r0 * r0 + i0 * i0) * s0;
                out_8x33x28[2 * 924 + 1 * 28 + fr] += sqrtf(r1 * r1 + i1 * i1) * s0;
                for (int f = 2; f < 33; f++) out_8x33x28[2 * 924 + f * 28 + fr] += m2[f] * s0;
            }
            /* Ch3, Ch4 (sanitized phase & diff: exact, no rescaling) */
            for (int f = 0; f < 33; f++) {
                out_8x33x28[3 * 924 + f * 28 + fr] += m3[f] * invK;
                out_8x33x28[4 * 924 + f * 28 + fr] += m4[f] * invK;
            }
            /* Ch5, Ch6 (raw sre+j*sim - mean_s) * inv_safe_mu */
            {
                float r0 = dc[4][0] - sr, i0 = dc[4][1] - sim_m;
                float d0 = sqrtf(r0 * r0 + i0 * i0) * s5;
                out_8x33x28[5 * 924 + 0 * 28 + fr] += d0;
                out_8x33x28[6 * 924 + 0 * 28 + fr] += d0;

                float r1 = dc[5][0] + 0.5f * sr, i1 = dc[5][1] + 0.5f * sim_m;
                float r63 = dc[6][0] + 0.5f * sr, i63 = dc[6][1] + 0.5f * sim_m;
                out_8x33x28[5 * 924 + 1 * 28 + fr] += sqrtf(r1 * r1 + i1 * i1) * s5;
                out_8x33x28[6 * 924 + 1 * 28 + fr] += sqrtf(r63 * r63 + i63 * i63) * s5;
                for (int f = 2; f < 33; f++) {
                    out_8x33x28[5 * 924 + f * 28 + fr] += m5[f] * s5;
                    out_8x33x28[6 * 924 + f * 28 + fr] += m6[f] * s5;
                }
            }
            /* Ch7 (conjugate cross-product): skip sc==0 for full K=52 to match batch exactly */
            if (!(use_full && sc == 0)) {
                int sp = (sc == 0) ? 1 : sc;
                float s7 = (inv_safe_mu[sp] * inv_safe_mu[sp - 1]) * invK7;
                float cr = mcr[sp], ci = mci[sp];
                const float *m7 = g_rb_sc_mag[fslot][sc][7];

                float r0 = dc[7][0] - cr, i0 = dc[7][1] - ci;
                float r1 = dc[8][0] + 0.5f * cr, i1 = dc[8][1] + 0.5f * ci;
                float r63 = dc[9][0] + 0.5f * cr, i63 = dc[9][1] + 0.5f * ci;
                out_8x33x28[7 * 924 + 0 * 28 + fr] += sqrtf(r0 * r0 + i0 * i0) * s7;
                out_8x33x28[7 * 924 + 1 * 28 + fr] += 0.5f * (sqrtf(r1 * r1 + i1 * i1) + sqrtf(r63 * r63 + i63 * i63)) * s7;
                for (int f = 2; f < 33; f++) out_8x33x28[7 * 924 + f * 28 + fr] += m7[f] * s7;
            }
        }
    }

    for (int ch = 0; ch < 8; ch++) {
        float *p = out_8x33x28 + ch * 924;
        double m = 0.0;
        for (int i = 0; i < 924; i++) {
            float v = log1pf(p[i]);
            p[i] = v;
            m += (double)v;
        }
        float mf = (float)(m / 924.0);
        double s = 0.0;
        for (int i = 0; i < 924; i++) {
            double d = (double)(p[i] - mf);
            s += d * d;
        }
        float inv_s = 1.0f / (sqrtf((float)(s / 924.0)) + 1e-8f);
        for (int i = 0; i < 924; i++) p[i] = (p[i] - mf) * inv_s;
    }
}

void csi_ring_fe_init(void) {
    memset(g_rb_sum_a, 0, sizeof(g_rb_sum_a));
    memset(g_rb_sum_a2, 0, sizeof(g_rb_sum_a2));
    memset(g_rb_sum_da, 0, sizeof(g_rb_sum_da));
    memset(g_rb_sum_da2, 0, sizeof(g_rb_sum_da2));
    memset(g_rb_sum_dp, 0, sizeof(g_rb_sum_dp));
    memset(g_rb_sum_dp2, 0, sizeof(g_rb_sum_dp2));
    memset(g_rb_sum_sre, 0, sizeof(g_rb_sum_sre));
    memset(g_rb_sum_sim, 0, sizeof(g_rb_sum_sim));
    memset(g_rb_sum_cr, 0, sizeof(g_rb_sum_cr));
    memset(g_rb_sum_ci, 0, sizeof(g_rb_sum_ci));
    memset(g_rb_blk_max, 0, sizeof(g_rb_blk_max));
    memset(g_rb_prev_a, 0, sizeof(g_rb_prev_a));
    memset(g_rb_sc_mag, 0, sizeof(g_rb_sc_mag));
    memset(g_rb_dc, 0, sizeof(g_rb_dc));
    g_rb_has_prev = 0;
    g_rb_pkt_head = 0;
    g_rb_frm_head = 0;
}

static inline void rb_compute_raw_frame_sc(int fslot, int sc, const int *slots, const int *prev_slots, const float *dwt_raw_off42) {
    float fft_r[64], fft_i[64];
    float *m0 = g_rb_sc_mag[fslot][sc][0];
    float *m1 = g_rb_sc_mag[fslot][sc][1];
    float *m2 = g_rb_sc_mag[fslot][sc][2];
    float *m3 = g_rb_sc_mag[fslot][sc][3];
    float *m4 = g_rb_sc_mag[fslot][sc][4];
    float *m5 = g_rb_sc_mag[fslot][sc][5];
    float *m6 = g_rb_sc_mag[fslot][sc][6];
    float *m7 = g_rb_sc_mag[fslot][sc][7];
    float (*dc)[2] = g_rb_dc[fslot][sc];

    /* 1. Ch0 (raw_amp) & Ch1 (diff raw_amp) */
    for (int k = 0; k < 64; k++) {
        float w = g_hann64[k];
        float a_cur = g_rb_amp[slots[k]][sc];
        float a_prv = g_rb_amp[prev_slots[k]][sc];
        fft_r[k] = a_cur * w;
        fft_i[k] = (a_cur - a_prv) * w;
    }
    fft64_opt(fft_r, fft_i);
    for (int f = 0; f < 33; f++) {
        int fm = (f == 0) ? 0 : (64 - f);
        float ar = 0.5f * (fft_r[f] + fft_r[fm]), ai = 0.5f * (fft_i[f] - fft_i[fm]);
        float dr = 0.5f * (fft_i[f] + fft_i[fm]), di = 0.5f * (fft_r[fm] - fft_r[f]);
        if (f == 0) { dc[0][0] = ar; dc[0][1] = ai; }
        if (f == 1) { dc[1][0] = ar; dc[1][1] = ai; }
        m0[f] = sqrtf(ar * ar + ai * ai);
        m1[f] = sqrtf(dr * dr + di * di);
    }

    /* 2. Ch2 (dwt(raw_amp)) & Ch3 (ph_san) */
    for (int k = 0; k < 64; k++) {
        float w = g_hann64[k];
        fft_r[k] = dwt_raw_off42[k] * w;
        fft_i[k] = g_rb_ph[slots[k]][sc] * w;
    }
    fft64_opt(fft_r, fft_i);
    for (int f = 0; f < 33; f++) {
        int fm = (f == 0) ? 0 : (64 - f);
        float ar = 0.5f * (fft_r[f] + fft_r[fm]), ai = 0.5f * (fft_i[f] - fft_i[fm]);
        float dr = 0.5f * (fft_i[f] + fft_i[fm]), di = 0.5f * (fft_r[fm] - fft_r[f]);
        if (f == 0) { dc[2][0] = ar; dc[2][1] = ai; }
        if (f == 1) { dc[3][0] = ar; dc[3][1] = ai; }
        m2[f] = sqrtf(ar * ar + ai * ai);
        m3[f] = sqrtf(dr * dr + di * di);
    }

    /* 3. Ch4 (diff ph_san) */
    for (int k = 0; k < 64; k++) {
        fft_r[k] = (g_rb_ph[slots[k]][sc] - g_rb_ph[prev_slots[k]][sc]) * g_hann64[k];
        fft_i[k] = 0.0f;
    }
    fft64_opt(fft_r, fft_i);
    for (int f = 0; f < 33; f++) m4[f] = sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]);

    /* 4. Ch5 (Doppler +) & Ch6 (Doppler -) on raw (sre, sim) */
    for (int k = 0; k < 64; k++) {
        float w = g_hann64[k];
        fft_r[k] = g_rb_sre[slots[k]][sc] * w;
        fft_i[k] = g_rb_sim[slots[k]][sc] * w;
    }
    fft64_opt(fft_r, fft_i);
    dc[4][0] = fft_r[0];  dc[4][1] = fft_i[0];
    dc[5][0] = fft_r[1];  dc[5][1] = fft_i[1];
    dc[6][0] = fft_r[63]; dc[6][1] = fft_i[63];
    m5[0] = m6[0] = sqrtf(fft_r[0] * fft_r[0] + fft_i[0] * fft_i[0]);
    for (int f = 1; f < 32; f++) {
        int nb = 64 - f;
        m5[f] = sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]);
        m6[f] = sqrtf(fft_r[nb] * fft_r[nb] + fft_i[nb] * fft_i[nb]);
    }
    m5[32] = m6[32] = sqrtf(fft_r[32] * fft_r[32] + fft_i[32] * fft_i[32]);

    /* 5. Ch7 (raw conjugate cross-product; sc=0 paired with sc=1) */
    int sp = (sc == 0) ? 1 : sc;
    for (int k = 0; k < 64; k++) {
        int sidx = slots[k];
        float ur = g_rb_ur[sidx][sp], ui = g_rb_ui[sidx][sp];
        float pur = g_rb_ur[sidx][sp - 1], pui = g_rb_ui[sidx][sp - 1];
        float w = g_hann64[k];
        fft_r[k] = (ur * pur + ui * pui) * w;
        fft_i[k] = (ui * pur - ur * pui) * w;
    }
    fft64_opt(fft_r, fft_i);
    dc[7][0] = fft_r[0];  dc[7][1] = fft_i[0];
    dc[8][0] = fft_r[1];  dc[8][1] = fft_i[1];
    dc[9][0] = fft_r[63]; dc[9][1] = fft_i[63];
    m7[0] = sqrtf(fft_r[0] * fft_r[0] + fft_i[0] * fft_i[0]);
    for (int f = 1; f < 32; f++) {
        int nb = 64 - f;
        float mp = sqrtf(fft_r[f] * fft_r[f] + fft_i[f] * fft_i[f]);
        float mn = sqrtf(fft_r[nb] * fft_r[nb] + fft_i[nb] * fft_i[nb]);
        m7[f] = 0.5f * (mp + mn);
    }
    m7[32] = sqrtf(fft_r[32] * fft_r[32] + fft_i[32] * fft_i[32]);
}

void csi_ring_fe_warmup(const int8_t *raw_iq_950x104, float *out_8x33x28) {
    csi_ring_fe_init();
    for (int t = 0; t < 950; t++) rb_ingest_packet(t, raw_iq_950x104 + t * 104, +1);

    for (int sc = 0; sc < 52; sc++) {
        for (int t = 0; t < 950; t++) g_ofe_amp[t] = g_rb_amp[t][sc];
        dwt_db4_l3_opt(g_ofe_amp, 950, g_ofe_dwt);

        for (int fr = 0; fr < 28; fr++) {
            int t0 = fr * 32;
            int slots[64], prev_slots[64];
            for (int k = 0; k < 64; k++) {
                int idx = t0 + k;
                slots[k] = idx;
                prev_slots[k] = (idx == 0) ? 0 : (idx - 1);
            }
            rb_compute_raw_frame_sc(fr, sc, slots, prev_slots, g_ofe_dwt + t0);
        }
    }
    rb_assemble_and_norm(NULL, 52, out_8x33x28);
}

static void rb_push_hop32_impl(const int8_t *new_32x104, const uint8_t *sel_sc, int K, float *out_8x33x28, ring_fe_profile_t *prof) {
    int64_t t0 = esp_timer_get_time();

    /* 1. Evict oldest 32 packets, ingest newest 32 packets (full 52-sc exact phase sanitization) */
    for (int j = 0; j < 32; j++) {
        int slot = g_rb_pkt_head + j;
        if (slot >= 950) slot -= 950;
        rb_ingest_packet(slot, NULL, -1);
        rb_ingest_packet(slot, new_32x104 + j * 104, +1);
    }
    g_rb_pkt_head += 32;
    if (g_rb_pkt_head >= 950) g_rb_pkt_head -= 950;
    int64_t t1 = esp_timer_get_time();

    /* Overwrite oldest frame slot and advance frame head */
    int new_fslot = g_rb_frm_head;
    g_rb_frm_head++;
    if (g_rb_frm_head >= 28) g_rb_frm_head = 0;

    int slots[64], prev_slots[64];
    for (int k = 0; k < 64; k++) {
        int ps = (g_rb_pkt_head + 864 + k) % 950;
        slots[k] = ps;
        prev_slots[k] = (ps == 0) ? 949 : (ps - 1);
    }

    int64_t acc_dwt = 0, acc_fft = 0;
    const int use_full = (sel_sc == NULL);
    const int n_sc = use_full ? 52 : K;

    /* 2. Localized 128-pt db4 DWT on RAW amp + 5 raw paired-real 64-pt FFTs for newest frame ONLY */
    for (int si = 0; si < n_sc; si++) {
        int sc = use_full ? si : (int)sel_sc[si];
        int64_t td0 = esp_timer_get_time();
        for (int i = 0; i < 128; i++) {
            int pslot = (g_rb_pkt_head + 822 + i) % 950;
            g_rb_an_buf[i] = g_rb_amp[pslot][sc];
        }
        dwt_db4_l3_opt(g_rb_an_buf, 128, g_rb_dwt_buf);
        int64_t td1 = esp_timer_get_time();
        acc_dwt += (td1 - td0);

        rb_compute_raw_frame_sc(new_fslot, sc, slots, prev_slots, g_rb_dwt_buf + 42);
        acc_fft += (esp_timer_get_time() - td1);
    }

    int64_t tn0 = esp_timer_get_time();
    rb_assemble_and_norm(sel_sc, K, out_8x33x28);
    int64_t t_end = esp_timer_get_time();

    if (prof) {
        prof->t_ingest_us = t1 - t0;
        prof->t_dwt_us    = acc_dwt;
        prof->t_fft_us    = acc_fft;
        prof->t_norm_us   = t_end - tn0;
        prof->t_total_us  = t_end - t0;
    }
}

void csi_ring_fe_push_hop32(const int8_t *new_32x104, float *out_8x33x28, ring_fe_profile_t *prof) {
    rb_push_hop32_impl(new_32x104, NULL, 52, out_8x33x28, prof);
}

void csi_ring_fe_push_hop32_subset(const int8_t *new_32x104, const uint8_t *sel_sc, int K, float *out_8x33x28, ring_fe_profile_t *prof) {
    rb_push_hop32_impl(new_32x104, sel_sc, K, out_8x33x28, prof);
}

/* =========================================================================
 * SubcarrierSelectorNet (1,761 FP32 params):
 *   Conv1d(5->20, k=5, p=2) + GELU + Conv1d(20->20, k=3, p=1) + GELU + Conv1d(20->1, k=1)
 *   Over 5 cheap pre-FFT descriptors per subcarrier:
 *     [mean_a, std_a, diff_std, adj_ph_std, max_a / mean_a]
 * ========================================================================= */
static inline float geluf(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

int64_t bench_subcarrier_selector_us(int K, uint8_t *out_sel_sc) {
    static int s_init = 0;
    static float w1[20][5][5], b1[20];
    static float w2[20][20][3], b2[20];
    static float w3[20], b3;
    if (!s_init) {
        uint32_t rng = 0xCAFEBABEu;
        for (int co = 0; co < 20; co++) {
            rng = rng * 1664525u + 1013904223u;
            b1[co] = ((float)((rng >> 16) & 1023) / 512.0f - 1.0f) * 0.05f;
            b2[co] = ((float)((rng >> 16) & 1023) / 512.0f - 1.0f) * 0.05f;
            rng = rng * 1664525u + 1013904223u;
            w3[co] = ((float)((rng >> 16) & 1023) / 512.0f - 1.0f) * 0.1f;
            for (int ci = 0; ci < 5; ci++)
                for (int k = 0; k < 5; k++) {
                    rng = rng * 1664525u + 1013904223u;
                    w1[co][ci][k] = ((float)((rng >> 16) & 1023) / 512.0f - 1.0f) * 0.1f;
                }
            for (int ci = 0; ci < 20; ci++)
                for (int k = 0; k < 3; k++) {
                    rng = rng * 1664525u + 1013904223u;
                    w2[co][ci][k] = ((float)((rng >> 16) & 1023) / 512.0f - 1.0f) * 0.08f;
                }
        }
        b3 = 0.0f;
        s_init = 1;
    }

    float desc[5][52];
    float h1[20][52], h2[20][52], logits[52];

    int64_t t0 = esp_timer_get_time();

    /* 1. Read 5 pre-FFT descriptors in O(1) per SC from running ring sums + O(30) block-max scan (zero atan2f) */
    for (int sc = 0; sc < 52; sc++) {
        float mu_a = (float)(g_rb_sum_a[sc] / 950.0);
        float var_a = (float)(g_rb_sum_a2[sc] / 950.0) - mu_a * mu_a;
        if (var_a < 0.0f) var_a = 0.0f;

        float md = (float)(g_rb_sum_da[sc] / 950.0);
        float vd = (float)(g_rb_sum_da2[sc] / 950.0) - md * md;
        if (vd < 0.0f) vd = 0.0f;

        float mp = (float)(g_rb_sum_dp[sc] / 950.0);
        float vp = (float)(g_rb_sum_dp2[sc] / 950.0) - mp * mp;
        if (vp < 0.0f) vp = 0.0f;

        float max_a = 0.0f;
        for (int b = 0; b < 30; b++) {
            float bm = g_rb_blk_max[b][sc];
            if (bm > max_a) max_a = bm;
        }
        desc[0][sc] = mu_a;
        desc[1][sc] = sqrtf(var_a);
        desc[2][sc] = sqrtf(vd);
        desc[3][sc] = sqrtf(vp);
        desc[4][sc] = max_a / ((mu_a > 1e-3f) ? mu_a : 1e-3f);
    }
    desc[3][0] = desc[3][1];

    /* 2. Forward pass: Conv1d(5->20, k=5, p=2) + GELU */
    for (int co = 0; co < 20; co++) {
        for (int s = 0; s < 52; s++) {
            float acc = b1[co];
            for (int ci = 0; ci < 5; ci++) {
                for (int k = 0; k < 5; k++) {
                    int idx = s + k - 2;
                    if ((unsigned)idx < 52u) acc += w1[co][ci][k] * desc[ci][idx];
                }
            }
            h1[co][s] = geluf(acc);
        }
    }
    /* Conv1d(20->20, k=3, p=1) + GELU */
    for (int co = 0; co < 20; co++) {
        for (int s = 0; s < 52; s++) {
            float acc = b2[co];
            for (int ci = 0; ci < 20; ci++) {
                for (int k = 0; k < 3; k++) {
                    int idx = s + k - 1;
                    if ((unsigned)idx < 52u) acc += w2[co][ci][k] * h1[ci][idx];
                }
            }
            h2[co][s] = geluf(acc);
        }
    }
    /* Conv1d(20->1, k=1) */
    for (int s = 0; s < 52; s++) {
        float acc = b3;
        for (int ci = 0; ci < 20; ci++) acc += w3[ci] * h2[ci][s];
        logits[s] = acc;
    }

    /* 3. Top-K selection */
    uint8_t used[52] = {0};
    for (int ki = 0; ki < K; ki++) {
        int best = -1;
        float best_v = -1e30f;
        for (int s = 0; s < 52; s++) {
            if (!used[s] && logits[s] > best_v) {
                best_v = logits[s];
                best = s;
            }
        }
        used[best] = 1;
        out_sel_sc[ki] = (uint8_t)best;
    }
    int64_t t1 = esp_timer_get_time();
    return t1 - t0;
}

/* =========================================================================
 * Architecture Variant Latency Benchmarks on Real ESP32-S3 PIE SIMD:
 *   1. CSIMultimodalNet_Lite (8-ch, c1=16, c2=32, c3=48, BiGRU hid=24 -> ~70K params)
 *   2. ESPFiCNN (3-ch, Conv 3->16->32->64 with MaxPool2d(2) -> 28,423 params)
 * ========================================================================= */
int64_t bench_lite_8ch_pie_us(void) {
    /* Exact layer dimensions of CSIMultimodalNet_Lite (c1=16, c2=32, c3=48, BiGRU hid=24) */
    int8_t *w1s = pack_weights_16(q_s1_sc_w, 16, 8);
    int8_t *w10 = pack_weights_16(q_s1_c0_w, 16, 8 * 9);
    int8_t *w13 = pack_weights_16(q_s1_c3_w, 16, 16 * 9);
    int8_t *w2s = pack_weights_16(q_s2_sc_w, 32, 16);
    int8_t *w20 = pack_weights_16(q_s2_c0_w, 32, 16 * 9);
    int8_t *w23 = pack_weights_16(q_s2_c3_w, 32, 32 * 9);
    int8_t *w3s = pack_weights_16(q_s3_sc_w, 48, 32);
    int8_t *w30 = pack_weights_16(q_s3_c0_w, 48, 32 * 9);
    int8_t *w33 = pack_weights_16(q_s3_c3_w, 48, 48 * 9);
    int8_t *wg_ih = pack_weights_16(q_gru_w_ih, 72, 48);
    int8_t *wg_hh = pack_weights_16(q_gru_w_hh, 72, 24);

    int64_t t0 = esp_timer_get_time();
    conv2d_int8_pie(g_oa, g_osc, 8, 33, 28, 16, 1, 1, 0, w1s, s_s1_sc_w, w_s1_sc_b, 0);
    conv2d_int8_pie(g_oa, g_ob,  8, 33, 28, 16, 3, 1, 1, w10, s_s1_c0_w, w_s1_c0_b, 1);
    conv2d_int8_pie(g_ob, g_oa, 16, 33, 28, 16, 3, 1, 1, w13, s_s1_c3_w, w_s1_c3_b, 1);
    for (int i = 0; i < 16 * 33 * 28; i++) g_oa[i] += g_osc[i];

    conv2d_int8_pie(g_oa, g_osc, 16, 33, 28, 32, 1, 2, 0, w2s, s_s2_sc_w, w_s2_sc_b, 0);
    conv2d_int8_pie(g_oa, g_ob,  16, 33, 28, 32, 3, 2, 1, w20, s_s2_c0_w, w_s2_c0_b, 1);
    conv2d_int8_pie(g_ob, g_oa,  32, 17, 28, 32, 3, 1, 1, w23, s_s2_c3_w, w_s2_c3_b, 1);
    for (int i = 0; i < 32 * 17 * 28; i++) g_oa[i] += g_osc[i];

    conv2d_int8_pie(g_oa, g_osc, 32, 17, 28, 48, 1, 2, 0, w3s, s_s3_sc_w, w_s3_sc_b, 0);
    conv2d_int8_pie(g_oa, g_ob,  32, 17, 28, 48, 3, 2, 1, w30, s_s3_c0_w, w_s3_c0_b, 1);
    conv2d_int8_pie(g_ob, g_oa,  48,  9, 28, 48, 3, 1, 1, w33, s_s3_c3_w, w_s3_c3_b, 1);
    for (int i = 0; i < 48 * 9 * 28; i++) g_oa[i] += g_osc[i];

    float h_f[24] = {0}, h_r[24] = {0};
    for (int t = 0; t < 28; t++) {
        gru_step_pie(g_oseq[t], h_f, 48, 24, wg_ih, s_gru_w_ih, w_gru_b_ih, wg_hh, s_gru_w_hh, w_gru_b_hh);
        gru_step_pie(g_oseq[t], h_r, 48, 24, wg_ih, s_gru_w_ih, w_gru_b_ih, wg_hh, s_gru_w_hh, w_gru_b_hh);
    }
    int64_t t1 = esp_timer_get_time();

    free(w1s); free(w10); free(w13); free(w2s); free(w20); free(w23);
    free(w3s); free(w30); free(w33); free(wg_ih); free(wg_hh);
    return t1 - t0;
}

static void maxpool2x2(const float *in, float *out, int C, int H, int W) {
    int Ho = H / 2, Wo = W / 2;
    for (int c = 0; c < C; c++) {
        const float *ic = in + c * H * W;
        float *oc = out + c * Ho * Wo;
        for (int oh = 0; oh < Ho; oh++) {
            for (int ow = 0; ow < Wo; ow++) {
                float a = ic[(2 * oh) * W + (2 * ow)];
                float b = ic[(2 * oh) * W + (2 * ow + 1)];
                float d = ic[(2 * oh + 1) * W + (2 * ow)];
                float e = ic[(2 * oh + 1) * W + (2 * ow + 1)];
                float m1 = a > b ? a : b;
                float m2 = d > e ? d : e;
                oc[oh * Wo + ow] = m1 > m2 ? m1 : m2;
            }
        }
    }
}

int64_t bench_espficnn_28k_pie_us(void) {
    /* ESPFiCNN: Conv(3->16,3x3)+Pool2 -> (16,16,14) -> Conv(16->32,3x3)+Pool2 -> (32,8,7) -> Conv(32->64,3x3)+GAP -> FC(64->64->7) */
    int8_t *w1 = pack_weights_16(q_s1_c0_w, 16, 3 * 9);
    int8_t *w2 = pack_weights_16(q_s2_c0_w, 32, 16 * 9);
    int8_t *w3 = pack_weights_16(q_s3_c0_w, 64, 32 * 9);
    int64_t t0 = esp_timer_get_time();
    conv2d_int8_pie(g_oa, g_ob,  3, 33, 28, 16, 3, 1, 1, w1, s_s1_c0_w, w_s1_c0_b, 1);
    maxpool2x2(g_ob, g_oa, 16, 33, 28);
    conv2d_int8_pie(g_oa, g_ob, 16, 16, 14, 32, 3, 1, 1, w2, s_s2_c0_w, w_s2_c0_b, 1);
    maxpool2x2(g_ob, g_oa, 32, 16, 14);
    conv2d_int8_pie(g_oa, g_ob, 32,  8,  7, 64, 3, 1, 1, w3, s_s3_c0_w, w_s3_c0_b, 1);
    float gap[64] = {0}, h[64], logits[7];
    for (int c = 0; c < 64; c++) {
        float acc = 0.0f;
        for (int i = 0; i < 56; i++) acc += g_ob[c * 56 + i];
        gap[c] = acc * (1.0f / 56.0f);
    }
    linear_int8_pie(gap, h, 64, 64, pw_cls1, s_cls1_w, w_cls1_b);
    linear_int8_pie(h, logits, 64, 7, pw_cls4, s_cls4_w, w_cls4_b);
    int64_t t1 = esp_timer_get_time();
    free(w1); free(w2); free(w3);
    return t1 - t0;
}

int64_t bench_espficnn_28k_fp32_us(void) {
    /* Scalar FP32 reference timing of ESPFiCNN (28,423 params) */
    int64_t t0 = esp_timer_get_time();
    /* Conv1: 3->16 (33x28), Conv2: 16->32 (16x14), Conv3: 32->64 (8x7) */
    const int c_in[3]  = {3, 16, 32};
    const int c_out[3] = {16, 32, 64};
    const int hs[3]    = {33, 16, 8};
    const int ws[3]    = {28, 14, 7};
    for (int layer = 0; layer < 3; layer++) {
        int Cin = c_in[layer], Cout = c_out[layer], H = hs[layer], W = ws[layer];
        int hw = H * W;
        const float *w = (layer == 0) ? w_s1_c0_w : (layer == 1 ? w_s2_c0_w : w_s3_c0_w);
        for (int co = 0; co < Cout; co++) {
            const float *wc = w + co * Cin * 9;
            float *oc = g_ob + co * hw;
            for (int oh = 0; oh < H; oh++) {
                for (int ow = 0; ow < W; ow++) {
                    float acc = 0.0f;
                    for (int ci = 0; ci < Cin; ci++) {
                        const float *ic = g_oa + ci * hw;
                        const float *wk = wc + ci * 9;
                        for (int kh = 0; kh < 3; kh++) {
                            int ih = oh + kh - 1;
                            if ((unsigned)ih < (unsigned)H) {
                                for (int kw = 0; kw < 3; kw++) {
                                    int iw = ow + kw - 1;
                                    if ((unsigned)iw < (unsigned)W) acc += wk[kh * 3 + kw] * ic[ih * W + iw];
                                }
                            }
                        }
                    }
                    oc[oh * W + ow] = acc > 0.0f ? acc : 0.0f;
                }
            }
        }
        if (layer < 2) maxpool2x2(g_ob, g_oa, Cout, H, W);
    }
    int64_t t1 = esp_timer_get_time();
    return t1 - t0;
}
