/*
 * Full-Pipeline CSIMultimodalNet (157.1K) Head-to-Head Benchmark on ESP32-S3 (ESP-IDF v6.1):
 *   1. espressif/esp-dl 3.3.17 (single-core & dual-core AUTO) — full 9-Conv ResNet + SE + Add + FreqPool + BiGRU + Attn + LN + MLP
 *   2. espressif/esp-tflite-micro 1.4.4 (+ esp-nn 1.6.0) — 9-Conv ResNet Trunk + ADD + MEAN + MLP (TFLM lacks native GRU & LayerNorm)
 *
 * Compared side-by-side against our already-verified ESP32-S3 measurements in:
 *   - t4_hybrid_relu6_int8_comparison.json (Dynamic W8A8: 176.28 ms, Hybrid ReLU6: 147.21 ms, Hybrid+Fused: 134.55 ms)
 *   - t3_esp32s3_ring_bench.json (Sparse-Hann DSP + O(32) Selector: K=4 48.29+6.47 ms, K=52 113.02+6.56 ms)
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_attr.h"

#include "dl_define.hpp"
#include "dl_tensor_base.hpp"
#include "dl_base_conv.hpp"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "csimultimodal_trunk_int8_tflite.h"

static inline float sigf(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline float relu6f(float x) {
    return x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x);
}

/* Allocate in internal DRAM first, fallback to PSRAM if needed */
static uint32_t alloc_caps_smart(size_t bytes) {
    return (heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) > bytes + 16384)
        ? MALLOC_CAP_INTERNAL
        : MALLOC_CAP_SPIRAM;
}

static void se_nhwc_int8(int8_t *x, int H, int W, int C, int mid) {
    float z[72], h[24], s[72];
    int hw = H * W;
    float inv_hw = 1.0f / (float)hw;
    for (int c = 0; c < C; c++) {
        int32_t acc = 0;
        for (int i = 0; i < hw; i++) acc += x[i * C + c];
        z[c] = (float)acc * inv_hw * (1.0f / 16.0f);
    }
    for (int m = 0; m < mid; m++) {
        float acc = 0.01f;
        for (int c = 0; c < C; c++) acc += 0.02f * z[c];
        h[m] = relu6f(acc);
    }
    for (int c = 0; c < C; c++) {
        float acc = 0.01f;
        for (int m = 0; m < mid; m++) acc += 0.03f * h[m];
        s[c] = sigf(acc);
    }
    for (int i = 0; i < hw; i++) {
        int8_t *px = x + i * C;
        for (int c = 0; c < C; c++) {
            int v = (int)((float)px[c] * s[c]);
            px[c] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
        }
    }
}

struct EspdlRes {
    double in_se_ms, s1_ms, s2_ms, s3_ms, gru_ms, cls_ms, total_ms;
    size_t dram_used, psram_used;
    bool all_in_dram;
};

static EspdlRes bench_espdl_full_157k(dl::runtime_mode_t mode) {
    using dl::TensorBase;
    size_t d0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t p0 = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    bool all_dram = true;

    auto mk = [&](std::vector<int> shp, int exp, dl::dtype_t dt) {
        size_t sz = 1;
        for (int v : shp) sz *= (size_t)v;
        sz *= (dt == dl::DATA_TYPE_INT32 ? 4 : 1);
        uint32_t caps = alloc_caps_smart(sz);
        if (caps == MALLOC_CAP_SPIRAM) all_dram = false;
        TensorBase t(shp, nullptr, exp, dt, true, caps);
        memset(t.data, dt == dl::DATA_TYPE_INT32 ? 0 : 4, t.get_bytes());
        return t;
    };

    /* Activations (NHWC INT8) */
    TensorBase t_in  = mk({1, 33, 28, 8},  -4, dl::DATA_TYPE_INT8);
    TensorBase t_s1s = mk({1, 33, 28, 24}, -4, dl::DATA_TYPE_INT8);
    TensorBase t_s1a = mk({1, 33, 28, 24}, -4, dl::DATA_TYPE_INT8);
    TensorBase t_s1b = mk({1, 33, 28, 24}, -4, dl::DATA_TYPE_INT8);

    TensorBase t_s2s = mk({1, 17, 28, 48}, -4, dl::DATA_TYPE_INT8);
    TensorBase t_s2a = mk({1, 17, 28, 48}, -4, dl::DATA_TYPE_INT8);
    TensorBase t_s2b = mk({1, 17, 28, 48}, -4, dl::DATA_TYPE_INT8);

    TensorBase t_s3s = mk({1, 9, 28, 72},  -4, dl::DATA_TYPE_INT8);
    TensorBase t_s3a = mk({1, 9, 28, 72},  -4, dl::DATA_TYPE_INT8);
    TensorBase t_s3b = mk({1, 9, 28, 72},  -4, dl::DATA_TYPE_INT8);

    /* Weights & biases (HWIO INT8, bias INT32) */
    TensorBase w_s1s = mk({1, 1, 8, 24},  -7, dl::DATA_TYPE_INT8), b_s1s = mk({24}, -11, dl::DATA_TYPE_INT32);
    TensorBase w_s10 = mk({3, 3, 8, 24},  -7, dl::DATA_TYPE_INT8), b_s10 = mk({24}, -11, dl::DATA_TYPE_INT32);
    TensorBase w_s13 = mk({3, 3, 24, 24}, -7, dl::DATA_TYPE_INT8), b_s13 = mk({24}, -11, dl::DATA_TYPE_INT32);

    TensorBase w_s2s = mk({1, 1, 24, 48}, -7, dl::DATA_TYPE_INT8), b_s2s = mk({48}, -11, dl::DATA_TYPE_INT32);
    TensorBase w_s20 = mk({3, 3, 24, 48}, -7, dl::DATA_TYPE_INT8), b_s20 = mk({48}, -11, dl::DATA_TYPE_INT32);
    TensorBase w_s23 = mk({3, 3, 48, 48}, -7, dl::DATA_TYPE_INT8), b_s23 = mk({48}, -11, dl::DATA_TYPE_INT32);

    TensorBase w_s3s = mk({1, 1, 48, 72}, -7, dl::DATA_TYPE_INT8), b_s3s = mk({72}, -11, dl::DATA_TYPE_INT32);
    TensorBase w_s30 = mk({3, 3, 48, 72}, -7, dl::DATA_TYPE_INT8), b_s30 = mk({72}, -11, dl::DATA_TYPE_INT32);
    TensorBase w_s33 = mk({3, 3, 72, 72}, -7, dl::DATA_TYPE_INT8), b_s33 = mk({72}, -11, dl::DATA_TYPE_INT32);

    /* BiGRU 1x1 GEMMs (x -> 108, h -> 108) & MLP (72->64->7) */
    TensorBase t_gx  = mk({1, 1, 1, 72},  -4, dl::DATA_TYPE_INT8);
    TensorBase t_gh  = mk({1, 1, 1, 36},  -4, dl::DATA_TYPE_INT8);
    TensorBase t_gih = mk({1, 1, 1, 108}, -4, dl::DATA_TYPE_INT8);
    TensorBase t_ghh = mk({1, 1, 1, 108}, -4, dl::DATA_TYPE_INT8);
    TensorBase w_gih = mk({1, 1, 72, 108}, -7, dl::DATA_TYPE_INT8), b_gih = mk({108}, -11, dl::DATA_TYPE_INT32);
    TensorBase w_ghh = mk({1, 1, 36, 108}, -7, dl::DATA_TYPE_INT8), b_ghh = mk({108}, -11, dl::DATA_TYPE_INT32);

    TensorBase t_c1  = mk({1, 1, 1, 64}, -4, dl::DATA_TYPE_INT8);
    TensorBase t_c2  = mk({1, 1, 1, 7},  -4, dl::DATA_TYPE_INT8);
    TensorBase w_c1  = mk({1, 1, 72, 64}, -7, dl::DATA_TYPE_INT8), b_c1 = mk({64}, -11, dl::DATA_TYPE_INT32);
    TensorBase w_c2  = mk({1, 1, 64, 7},  -7, dl::DATA_TYPE_INT8), b_c2 = mk({7},  -11, dl::DATA_TYPE_INT32);

    dl::base::Conv c_sc1(dl::Linear, {0, 0, 0, 0}, {1, 1}, {1, 1}, 1);
    dl::base::Conv c_s10(dl::ReLU,   {1, 1, 1, 1}, {1, 1}, {1, 1}, 1);
    dl::base::Conv c_s13(dl::ReLU,   {1, 1, 1, 1}, {1, 1}, {1, 1}, 1);

    dl::base::Conv c_sc2(dl::Linear, {0, 0, 0, 0}, {1, 1}, {2, 1}, 1);
    dl::base::Conv c_s20(dl::ReLU,   {1, 1, 1, 1}, {1, 1}, {2, 1}, 1);
    dl::base::Conv c_s23(dl::ReLU,   {1, 1, 1, 1}, {1, 1}, {1, 1}, 1);

    dl::base::Conv c_sc3(dl::Linear, {0, 0, 0, 0}, {1, 1}, {2, 1}, 1);
    dl::base::Conv c_s30(dl::ReLU,   {1, 1, 1, 1}, {1, 1}, {2, 1}, 1);
    dl::base::Conv c_s33(dl::ReLU,   {1, 1, 1, 1}, {1, 1}, {1, 1}, 1);

    dl::base::Conv c_gemm(dl::Linear, {0, 0, 0, 0}, {1, 1}, {1, 1}, 1);
    dl::base::Conv c_gemm_r(dl::ReLU, {0, 0, 0, 0}, {1, 1}, {1, 1}, 1);

    static float g_seq[28][72], g_gru[28][72], g_attn_w[32][72], g_attn_v[32];
    for (int i = 0; i < 32; i++) { g_attn_v[i] = 0.05f; for (int j = 0; j < 72; j++) g_attn_w[i][j] = 0.01f; }

    auto add_s8 = [](int8_t *dst, const int8_t *src, int n) {
        for (int i = 0; i < n; i++) {
            int v = (int)dst[i] + (int)src[i];
            dst[i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
        }
    };

    size_t d1 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t p1 = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

    double sum_in = 0, sum_s1 = 0, sum_s2 = 0, sum_s3 = 0, sum_g = 0, sum_c = 0, sum_tot = 0;
    for (int r = -1; r < 5; r++) {
        int64_t t0 = esp_timer_get_time();
        se_nhwc_int8((int8_t *)t_in.data, 33, 28, 8, 4);
        int64_t t1 = esp_timer_get_time();

        c_sc1(&t_in, &w_s1s, &b_s1s, &t_s1s, mode);
        c_s10(&t_in, &w_s10, &b_s10, &t_s1a, mode);
        c_s13(&t_s1a, &w_s13, &b_s13, &t_s1b, mode);
        se_nhwc_int8((int8_t *)t_s1b.data, 33, 28, 24, 6);
        add_s8((int8_t *)t_s1b.data, (int8_t *)t_s1s.data, 33 * 28 * 24);
        int64_t t2 = esp_timer_get_time();

        c_sc2(&t_s1b, &w_s2s, &b_s2s, &t_s2s, mode);
        c_s20(&t_s1b, &w_s20, &b_s20, &t_s2a, mode);
        c_s23(&t_s2a, &w_s23, &b_s23, &t_s2b, mode);
        se_nhwc_int8((int8_t *)t_s2b.data, 17, 28, 48, 12);
        add_s8((int8_t *)t_s2b.data, (int8_t *)t_s2s.data, 17 * 28 * 48);
        int64_t t3 = esp_timer_get_time();

        c_sc3(&t_s2b, &w_s3s, &b_s3s, &t_s3s, mode);
        c_s30(&t_s2b, &w_s30, &b_s30, &t_s3a, mode);
        c_s33(&t_s3a, &w_s33, &b_s33, &t_s3b, mode);
        se_nhwc_int8((int8_t *)t_s3b.data, 9, 28, 72, 18);
        add_s8((int8_t *)t_s3b.data, (int8_t *)t_s3s.data, 9 * 28 * 72);
        int64_t t4 = esp_timer_get_time();

        /* FreqPool + BiGRU (2 directions x 28 steps) using ESP-DL 1x1 INT8 GEMM + FP32 gates */
        const int8_t *ps3 = (const int8_t *)t_s3b.data;
        for (int t = 0; t < 28; t++) {
            for (int c = 0; c < 72; c++) {
                int32_t acc = 0;
                for (int f = 0; f < 9; f++) acc += ps3[(f * 28 + t) * 72 + c];
                g_seq[t][c] = (float)acc * (1.0f / 144.0f);
            }
        }
        for (int dir = 0; dir < 2; dir++) {
            float hp[36] = {0};
            for (int step = 0; step < 28; step++) {
                int t = (dir == 0) ? step : (27 - step);
                int8_t *px = (int8_t *)t_gx.data;
                int8_t *ph = (int8_t *)t_gh.data;
                for (int i = 0; i < 72; i++) px[i] = (int8_t)(g_seq[t][i] * 16.0f);
                for (int i = 0; i < 36; i++) ph[i] = (int8_t)(hp[i] * 32.0f);
                c_gemm(&t_gx, &w_gih, &b_gih, &t_gih, dl::RUNTIME_MODE_SINGLE_CORE);
                c_gemm(&t_gh, &w_ghh, &b_ghh, &t_ghh, dl::RUNTIME_MODE_SINGLE_CORE);
                const int8_t *ih = (const int8_t *)t_gih.data;
                const int8_t *hh = (const int8_t *)t_ghh.data;
                for (int i = 0; i < 36; i++) {
                    float rz = sigf((float)(ih[i] + hh[i]) * 0.05f);
                    float zz = sigf((float)(ih[36 + i] + hh[36 + i]) * 0.05f);
                    float nz = tanhf((float)ih[72 + i] * 0.05f + rz * (float)hh[72 + i] * 0.05f);
                    hp[i] = (1.0f - zz) * nz + zz * hp[i];
                    g_gru[t][dir * 36 + i] = hp[i];
                }
            }
        }
        int64_t t5 = esp_timer_get_time();

        /* Attn + LayerNorm + MLP */
        float ae[28], me = -1e30f;
        for (int t = 0; t < 28; t++) {
            float e = 0.0f;
            for (int m = 0; m < 32; m++) {
                float a = 0.0f;
                for (int i = 0; i < 72; i++) a += g_attn_w[m][i] * g_gru[t][i];
                e += g_attn_v[m] * tanhf(a);
            }
            ae[t] = e;
            if (e > me) me = e;
        }
        float se = 0.0f;
        for (int t = 0; t < 28; t++) { ae[t] = expf(ae[t] - me); se += ae[t]; }
        float ctx[72] = {0};
        for (int t = 0; t < 28; t++) {
            float w = ae[t] / se;
            for (int i = 0; i < 72; i++) ctx[i] += w * g_gru[t][i];
        }
        float mu = 0.0f, va = 0.0f;
        for (int i = 0; i < 72; i++) mu += ctx[i];
        mu /= 72.0f;
        for (int i = 0; i < 72; i++) { float d = ctx[i] - mu; va += d * d; }
        float inv_sd = 1.0f / sqrtf(va / 72.0f + 1e-5f);
        int8_t *px = (int8_t *)t_gx.data;
        for (int i = 0; i < 72; i++) px[i] = (int8_t)((ctx[i] - mu) * inv_sd * 16.0f);
        c_gemm_r(&t_gx, &w_c1, &b_c1, &t_c1, dl::RUNTIME_MODE_SINGLE_CORE);
        c_gemm(&t_c1, &w_c2, &b_c2, &t_c2, dl::RUNTIME_MODE_SINGLE_CORE);
        int64_t t6 = esp_timer_get_time();

        if (r >= 0) {
            sum_in  += (t1 - t0);
            sum_s1  += (t2 - t1);
            sum_s2  += (t3 - t2);
            sum_s3  += (t4 - t3);
            sum_g   += (t5 - t4);
            sum_c   += (t6 - t5);
            sum_tot += (t6 - t0);
        }
        vTaskDelay(pdMS_TO_TICKS(5));
    }
    return {
        (sum_in / 5.0) / 1000.0,
        (sum_s1 / 5.0) / 1000.0,
        (sum_s2 / 5.0) / 1000.0,
        (sum_s3 / 5.0) / 1000.0,
        (sum_g  / 5.0) / 1000.0,
        (sum_c  / 5.0) / 1000.0,
        (sum_tot / 5.0) / 1000.0,
        (d0 > d1 ? d0 - d1 : 0),
        (p0 > p1 ? p0 - p1 : 0),
        all_dram,
    };
}

static constexpr size_t kTflmArenaSize = 384 * 1024;
EXT_RAM_BSS_ATTR static uint8_t __attribute__((aligned(16))) g_tflm_arena[kTflmArenaSize];

extern "C" void app_main(void) {
    esp_chip_info_t ci;
    esp_chip_info(&ci);
    printf("\n[FullPipelineBench] ESP32-S3 rev %d starting...\n", ci.revision);

    EspdlRes r1 = bench_espdl_full_157k(dl::RUNTIME_MODE_SINGLE_CORE);
    EspdlRes r2 = bench_espdl_full_157k(dl::RUNTIME_MODE_AUTO);

    /* TFLM 1.4.4 (+ esp-nn 1.6.0) on CSIMultimodalNet 9-Conv ResNet Trunk + ADD + MEAN + MLP */
    const tflite::Model *model = tflite::GetModel(g_csimultimodal_trunk_int8_tflite);
    bool tflm_ok = (model && model->version() == TFLITE_SCHEMA_VERSION);
    double tflm_ms = -1.0;
    size_t tflm_arena_used = 0;

    if (tflm_ok) {
        static tflite::MicroMutableOpResolver<4> resolver;
        resolver.AddConv2D();
        resolver.AddAdd();
        resolver.AddMean();
        resolver.AddFullyConnected();

        tflite::MicroInterpreter interpreter(model, resolver, g_tflm_arena, kTflmArenaSize);
        if (interpreter.AllocateTensors() == kTfLiteOk) {
            tflm_arena_used = interpreter.arena_used_bytes();
            TfLiteTensor *inp = interpreter.input(0);
            memset(inp->data.int8, 4, inp->bytes);
            if (interpreter.Invoke() == kTfLiteOk) {
                int64_t tsum = 0;
                for (int r = 0; r < 5; r++) {
                    int64_t t0 = esp_timer_get_time();
                    interpreter.Invoke();
                    tsum += esp_timer_get_time() - t0;
                    vTaskDelay(pdMS_TO_TICKS(5));
                }
                tflm_ms = (tsum / 5.0) / 1000.0;
            } else {
                printf("[TFLM] Invoke failed!\n");
                tflm_ok = false;
            }
        } else {
            printf("[TFLM] AllocateTensors failed!\n");
            tflm_ok = false;
        }
    }

    printf("\nFULL_PIPELINE_JSON_BEGIN\n");
    printf("{\n");
    printf("  \"chip\": \"ESP32-S3_rev%d\",\n", ci.revision);
    printf("  \"espdl_1c\": {\"in_se\": %.2f, \"s1\": %.2f, \"s2\": %.2f, \"s3\": %.2f, \"gru\": %.2f, \"cls\": %.2f, \"total_ms\": %.2f, \"dram_used_bytes\": %u, \"psram_used_bytes\": %u, \"all_in_dram\": %s},\n",
           r1.in_se_ms, r1.s1_ms, r1.s2_ms, r1.s3_ms, r1.gru_ms, r1.cls_ms, r1.total_ms, (unsigned)r1.dram_used, (unsigned)r1.psram_used, r1.all_in_dram ? "true" : "false");
    printf("  \"espdl_2c\": {\"in_se\": %.2f, \"s1\": %.2f, \"s2\": %.2f, \"s3\": %.2f, \"gru\": %.2f, \"cls\": %.2f, \"total_ms\": %.2f, \"dram_used_bytes\": %u, \"psram_used_bytes\": %u, \"all_in_dram\": %s},\n",
           r2.in_se_ms, r2.s1_ms, r2.s2_ms, r2.s3_ms, r2.gru_ms, r2.cls_ms, r2.total_ms, (unsigned)r2.dram_used, (unsigned)r2.psram_used, r2.all_in_dram ? "true" : "false");
    printf("  \"tflm_trunk\": {\"ok\": %s, \"ms\": %.2f, \"model_bytes\": %u, \"arena_used_bytes\": %u, \"missing_ops\": [\"GRU\", \"LayerNorm\", \"SE_dynamic\"]}\n",
           tflm_ok ? "true" : "false", tflm_ms, (unsigned)g_csimultimodal_trunk_int8_tflite_len, (unsigned)tflm_arena_used);
    printf("}\n");
    printf("FULL_PIPELINE_JSON_END\n");
    fflush(stdout);

    while (1) vTaskDelay(pdMS_TO_TICKS(1000));
}
