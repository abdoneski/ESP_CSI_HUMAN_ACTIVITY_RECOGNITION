#include <stdio.h>
#include <string.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "csi_net_infer.h"
#include "csi_opt_kernels.h"

EXT_RAM_BSS_ATTR static int8_t g_raw_iq[950 * 104];
EXT_RAM_BSS_ATTR static float g_feat_base[8 * 33 * 28];
EXT_RAM_BSS_ATTR static float g_feat_opt[8 * 33 * 28];

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(500));
    esp_chip_info_t ci;
    esp_chip_info(&ci);

    /* Generate realistic deterministic non-trivial raw I/Q frame (modulated sinusoids + noise) */
    uint32_t rng = 0x12345678u;
    for (int t = 0; t < 950; t++) {
        for (int sc = 0; sc < 52; sc++) {
            rng = rng * 1664525u + 1013904223u;
            int n1 = (int)((rng >> 24) & 7) - 3;
            rng = rng * 1664525u + 1013904223u;
            int n2 = (int)((rng >> 24) & 7) - 3;
            float ang = 0.08f * t + 0.15f * sc + 0.4f * sinf(0.03f * t);
            float amp = 22.0f + 8.0f * sinf(0.05f * t + 0.07f * sc);
            int im = (int)(amp * sinf(ang)) + n1;
            int re = (int)(amp * cosf(ang)) + n2;
            if (im > 120) im = 120;
            if (im < -120) im = -120;
            if (re > 120) re = 120;
            if (re < -120) re = -120;
            g_raw_iq[t * 104 + sc * 2]     = (int8_t)im;
            g_raw_iq[t * 104 + sc * 2 + 1] = (int8_t)re;
        }
    }

    csi_opt_init();

    /* 1. Feature extraction benchmark: Baseline vs Optimized (3 runs) */
    int64_t fe_base_sum = 0, fe_opt_sum = 0;
    fe_profile_t fep = {0};
    for (int r = 0; r < 3; r++) {
        int64_t t0 = esp_timer_get_time();
        csi_extract_features_c(g_raw_iq, g_feat_base);
        fe_base_sum += (esp_timer_get_time() - t0);

        csi_extract_features_opt(g_raw_iq, g_feat_opt, &fep);
        fe_opt_sum += fep.t_total_us;
        vTaskDelay(pdMS_TO_TICKS(10));
    }
    float max_fe_diff = 0.0f;
    for (int i = 0; i < 8 * 33 * 28; i++) {
        float d = fabsf(g_feat_base[i] - g_feat_opt[i]);
        if (d > max_fe_diff) max_fe_diff = d;
    }

    /* 2. Full 157K CSIMultimodalNet Inference: Baseline FP32 vs Baseline INT8 vs PIE-SIMD INT8 */
    float log_f32[7], log_i8[7], log_pie[7];
    int64_t t0 = esp_timer_get_time();
    csi_net_forward_fp32(g_feat_base, log_f32);
    int64_t t_f32_us = esp_timer_get_time() - t0;

    t0 = esp_timer_get_time();
    csi_net_forward_int8(g_feat_base, log_i8);
    int64_t t_i8_base_us = esp_timer_get_time() - t0;

    infer_profile_t infp = {0};
    int64_t pie_sum = 0;
    for (int r = 0; r < 5; r++) {
        csi_net_forward_int8_pie(g_feat_base, log_pie, &infp);
        pie_sum += infp.t_total_us;
        vTaskDelay(pdMS_TO_TICKS(10));
    }
    float max_pie_vs_i8 = 0.0f, max_pie_vs_f32 = 0.0f;
    for (int i = 0; i < 7; i++) {
        float d1 = fabsf(log_pie[i] - log_i8[i]);
        float d2 = fabsf(log_pie[i] - log_f32[i]);
        if (d1 > max_pie_vs_i8) max_pie_vs_i8 = d1;
        if (d2 > max_pie_vs_f32) max_pie_vs_f32 = d2;
    }

    /* 3. Smaller variants: Lite 8-ch (~70K) PIE-INT8 and ESPFiCNN (28K) PIE-INT8 & FP32 */
    int64_t lite_sum = 0, espfi_pie_sum = 0, espfi_f32_sum = 0;
    for (int r = 0; r < 5; r++) {
        lite_sum += bench_lite_8ch_pie_us();
        espfi_pie_sum += bench_espficnn_28k_pie_us();
        espfi_f32_sum += bench_espficnn_28k_fp32_us();
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    printf("\nOPT_BENCH_JSON_BEGIN\n");
    printf("{\n");
    printf("  \"chip\": \"ESP32-S3_rev%d\",\n", ci.revision);
    printf("  \"free_internal_dram_bytes\": %u,\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    printf("  \"free_psram_bytes\": %u,\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    printf("  \"fe_base_ms\": %.2f,\n", (fe_base_sum / 3.0) / 1000.0);
    printf("  \"fe_opt_ms\": %.2f,\n", (fe_opt_sum / 3.0) / 1000.0);
    printf("  \"fe_opt_breakdown_ms\": {\"phase\": %.2f, \"amp_conj\": %.2f, \"dwt\": %.2f, \"fft\": %.2f},\n",
           fep.t_phase_us / 1000.0, fep.t_amp_conj_us / 1000.0, fep.t_dwt_us / 1000.0, fep.t_fft_us / 1000.0);
    printf("  \"fe_max_abs_diff\": %.6e,\n", max_fe_diff);
    printf("  \"full157k_fp32_ms\": %.2f,\n", t_f32_us / 1000.0);
    printf("  \"full157k_int8_scalar_ms\": %.2f,\n", t_i8_base_us / 1000.0);
    printf("  \"full157k_int8_pie_ms\": %.2f,\n", (pie_sum / 5.0) / 1000.0);
    printf("  \"full157k_pie_breakdown_ms\": {\"in_se\": %.2f, \"s1\": %.2f, \"s2\": %.2f, \"s3\": %.2f, \"gru\": %.2f, \"cls\": %.2f},\n",
           infp.t_in_se_us / 1000.0, infp.t_s1_us / 1000.0, infp.t_s2_us / 1000.0,
           infp.t_s3_us / 1000.0, infp.t_gru_us / 1000.0, infp.t_cls_us / 1000.0);
    printf("  \"full157k_pie_vs_scalar_int8_max_diff\": %.6e,\n", max_pie_vs_i8);
    printf("  \"full157k_pie_vs_fp32_max_diff\": %.6e,\n", max_pie_vs_f32);
    printf("  \"lite_8ch_int8_pie_ms\": %.2f,\n", (lite_sum / 5.0) / 1000.0);
    printf("  \"espficnn_28k_int8_pie_ms\": %.2f,\n", (espfi_pie_sum / 5.0) / 1000.0);
    printf("  \"espficnn_28k_fp32_ms\": %.2f\n", (espfi_f32_sum / 5.0) / 1000.0);
    printf("}\n");
    printf("OPT_BENCH_JSON_END\n");
    fflush(stdout);

    while (1) vTaskDelay(pdMS_TO_TICKS(1000));
}
