#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "driver/temperature_sensor.h"
#include "csi_net_infer.h"
#include "csi_opt_kernels.h"

#define TOTAL_PKTS (950 + 10 * 32) /* 1270 packets: 950 warmup + 10 x 32-pkt hops */
#define N_DEADLINE_HOPS 200

EXT_RAM_BSS_ATTR static int8_t g_stream_iq[TOTAL_PKTS * 104];
EXT_RAM_BSS_ATTR static float  g_feat_batch[8 * 33 * 28];
EXT_RAM_BSS_ATTR static float  g_feat_ring[8 * 33 * 28];
EXT_RAM_BSS_ATTR static uint32_t g_hop_us[N_DEADLINE_HOPS];

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static void compute_hop_stats(const uint32_t *arr, int n, double *out_min, double *out_p50,
                              double *out_p95, double *out_p99, double *out_max,
                              double *out_mean, double *out_std, int *out_missed) {
    uint32_t *tmp = (uint32_t *)malloc(sizeof(uint32_t) * n);
    double sum = 0.0;
    int missed = 0;
    for (int i = 0; i < n; i++) {
        tmp[i] = arr[i];
        sum += (double)arr[i];
        if (arr[i] > 320000u) missed++;
    }
    double mean = sum / n;
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)arr[i] - mean;
        var += d * d;
    }
    double sd = (n > 1) ? sqrt(var / (n - 1)) : 0.0;
    qsort(tmp, n, sizeof(uint32_t), cmp_u32);
    *out_min    = tmp[0] / 1000.0;
    *out_p50    = tmp[n / 2] / 1000.0;
    *out_p95    = tmp[(int)((n - 1) * 0.95)] / 1000.0;
    *out_p99    = tmp[(int)((n - 1) * 0.99)] / 1000.0;
    *out_max    = tmp[n - 1] / 1000.0;
    *out_mean   = mean / 1000.0;
    *out_std    = sd / 1000.0;
    *out_missed = missed;
    free(tmp);
}

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(500));
    esp_chip_info_t ci;
    esp_chip_info(&ci);

    /* 0. Built-in ESP32-S3 on-die temperature sensor */
    temperature_sensor_handle_t tsens = NULL;
    temperature_sensor_config_t tcfg = TEMPERATURE_SENSOR_CONFIG_DEFAULT(10, 80);
    float temp_base_c = -999.0f, temp_k4_c = -999.0f, temp_k52_c = -999.0f;
    int tsens_ok = (temperature_sensor_install(&tcfg, &tsens) == ESP_OK &&
                    temperature_sensor_enable(tsens) == ESP_OK);
    if (tsens_ok) {
        temperature_sensor_get_celsius(tsens, &temp_base_c);
    }

    /* Deterministic non-trivial 1270-packet raw I/Q stream (modulated sinusoids + noise) */
    uint32_t rng = 0x12345678u;
    for (int t = 0; t < TOTAL_PKTS; t++) {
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
            g_stream_iq[t * 104 + sc * 2]     = (int8_t)im;
            g_stream_iq[t * 104 + sc * 2 + 1] = (int8_t)re;
        }
    }

    csi_opt_init();
    csi_ring_fe_init();

    /* 1. Full Batch DSP Feature Extraction Baseline (3 runs on final window t=320..1269) */
    const int8_t *final_win = g_stream_iq + 320 * 104;
    int64_t fe_batch_sum = 0;
    fe_profile_t fep = {0};
    for (int r = 0; r < 3; r++) {
        csi_extract_features_opt(final_win, g_feat_batch, &fep);
        fe_batch_sum += fep.t_total_us;
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    /* 2. Incremental Ring-Buffer Warmup (t=0..949) + 10 Consecutive 32-Packet Hops (K=52) */
    int64_t tw0 = esp_timer_get_time();
    csi_ring_fe_warmup(g_stream_iq, g_feat_ring);
    int64_t warmup_us = esp_timer_get_time() - tw0;

    int64_t hop_sum_us = 0, hop_ingest_sum = 0, hop_dwt_sum = 0, hop_fft_sum = 0, hop_norm_sum = 0;
    ring_fe_profile_t rprof = {0};
    for (int h = 0; h < 10; h++) {
        const int8_t *hop_ptr = g_stream_iq + (950 + h * 32) * 104;
        csi_ring_fe_push_hop32(hop_ptr, g_feat_ring, &rprof);
        hop_sum_us     += rprof.t_total_us;
        hop_ingest_sum += rprof.t_ingest_us;
        hop_dwt_sum    += rprof.t_dwt_us;
        hop_fft_sum    += rprof.t_fft_us;
        hop_norm_sum   += rprof.t_norm_us;
        vTaskDelay(pdMS_TO_TICKS(5));
    }

    /* 3. Per-channel & global feature fidelity on shifted window (t=320..1269): Ring vs Batch */
    float fe_max_diff = 0.0f, fe_sum_diff = 0.0f;
    float ch_max_diff[8] = {0}, ch_mean_diff[8] = {0};
    for (int ch = 0; ch < 8; ch++) {
        float csum = 0.0f, cmax = 0.0f;
        for (int i = 0; i < 924; i++) {
            int idx = ch * 924 + i;
            float d = fabsf(g_feat_batch[idx] - g_feat_ring[idx]);
            csum += d;
            if (d > cmax) cmax = d;
            fe_sum_diff += d;
            if (d > fe_max_diff) fe_max_diff = d;
        }
        ch_mean_diff[ch] = csum / 924.0f;
        ch_max_diff[ch]  = cmax;
    }
    float fe_mean_diff = fe_sum_diff / (float)(8 * 33 * 28);

    /* 4. Downstream PIE SIMD INT8 Inference (Dynamic vs Hybrid ReLU6 vs Hybrid+Fused-PIE) */
    float log_batch[7], log_ring[7], log_hyb[7], log_hyb_f[7];
    infer_profile_t infp = {0}, infp_dyn = {0}, infp_hyb = {0}, infp_hybf = {0};
    int64_t pie_sum = 0, s1_d = 0, s2_d = 0, s3_d = 0, gru_d = 0, cls_d = 0;
    for (int r = 0; r < 5; r++) {
        csi_net_forward_int8_pie(g_feat_batch, log_batch, &infp_dyn);
        pie_sum += infp_dyn.t_total_us;
        s1_d += infp_dyn.t_s1_us; s2_d += infp_dyn.t_s2_us; s3_d += infp_dyn.t_s3_us;
        gru_d += infp_dyn.t_gru_us; cls_d += infp_dyn.t_cls_us;
        vTaskDelay(pdMS_TO_TICKS(10));
    }
    csi_net_forward_int8_pie(g_feat_ring, log_ring, &infp);

    int64_t hyb_sum = 0, s1_h = 0, s2_h = 0, s3_h = 0, gru_h = 0, cls_h = 0;
    for (int r = 0; r < 5; r++) {
        csi_net_forward_int8_pie_hybrid(g_feat_batch, log_hyb, &infp_hyb, 0);
        hyb_sum += infp_hyb.t_total_us;
        s1_h += infp_hyb.t_s1_us; s2_h += infp_hyb.t_s2_us; s3_h += infp_hyb.t_s3_us;
        gru_h += infp_hyb.t_gru_us; cls_h += infp_hyb.t_cls_us;
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    int64_t hybf_sum = 0, s1_hf = 0, s2_hf = 0, s3_hf = 0, gru_hf = 0, cls_hf = 0;
    for (int r = 0; r < 5; r++) {
        csi_net_forward_int8_pie_hybrid(g_feat_batch, log_hyb_f, &infp_hybf, 1);
        hybf_sum += infp_hybf.t_total_us;
        s1_hf += infp_hybf.t_s1_us; s2_hf += infp_hybf.t_s2_us; s3_hf += infp_hybf.t_s3_us;
        gru_hf += infp_hybf.t_gru_us; cls_hf += infp_hybf.t_cls_us;
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    int pred_batch = 0, pred_ring = 0, pred_hyb = 0, pred_hybf = 0;
    float logit_max_diff = 0.0f, hyb_max_diff = 0.0f, hybf_vs_hyb_diff = 0.0f;
    for (int i = 0; i < 7; i++) {
        if (log_batch[i] > log_batch[pred_batch]) pred_batch = i;
        if (log_ring[i]  > log_ring[pred_ring])   pred_ring  = i;
        if (log_hyb[i]   > log_hyb[pred_hyb])     pred_hyb   = i;
        if (log_hyb_f[i] > log_hyb_f[pred_hybf])  pred_hybf  = i;
        float d = fabsf(log_batch[i] - log_ring[i]);
        if (d > logit_max_diff) logit_max_diff = d;
        float dh = fabsf(log_batch[i] - log_hyb[i]);
        if (dh > hyb_max_diff) hyb_max_diff = dh;
        float df = fabsf(log_hyb[i] - log_hyb_f[i]);
        if (df > hybf_vs_hyb_diff) hybf_vs_hyb_diff = df;
    }

    int64_t lite_sum = 0;
    for (int r = 0; r < 5; r++) {
        lite_sum += bench_lite_8ch_pie_us();
        vTaskDelay(pdMS_TO_TICKS(5));
    }

    double fe_batch_ms = (fe_batch_sum / 3.0) / 1000.0;
    double fe_ring_ms  = (hop_sum_us / 10.0) / 1000.0;
    double full_pie_ms = (pie_sum / 5.0) / 1000.0;
    double lite_pie_ms = (lite_sum / 5.0) / 1000.0;

    /* 5. Silicon K-subset sweep (K in {4, 8, 16, 52}) + SubcarrierSelectorNet (1,761 params) */
    const int ks[4] = {4, 8, 16, 52};
    double sel_ms[4], k_dsp_ms[4], k_ing_ms[4], k_dwt_ms[4], k_fft_ms[4], k_nrm_ms[4];
    uint8_t sel_sc[52];

    for (int ki = 0; ki < 4; ki++) {
        int K = ks[ki];
        csi_ring_fe_warmup(g_stream_iq, g_feat_ring);

        int64_t ssum = 0;
        for (int r = 0; r < 10; r++) {
            ssum += bench_subcarrier_selector_us(K, sel_sc);
        }
        sel_ms[ki] = (ssum / 10.0) / 1000.0;

        int64_t kt = 0, king = 0, kdwt = 0, kfft = 0, knrm = 0;
        for (int h = 0; h < 10; h++) {
            const int8_t *hop_ptr = g_stream_iq + (950 + h * 32) * 104;
            if (K == 52) {
                csi_ring_fe_push_hop32(hop_ptr, g_feat_ring, &rprof);
            } else {
                csi_ring_fe_push_hop32_subset(hop_ptr, sel_sc, K, g_feat_ring, &rprof);
            }
            kt   += rprof.t_total_us;
            king += rprof.t_ingest_us;
            kdwt += rprof.t_dwt_us;
            kfft += rprof.t_fft_us;
            knrm += rprof.t_norm_us;
            vTaskDelay(pdMS_TO_TICKS(5));
        }
        k_dsp_ms[ki] = (kt / 10.0) / 1000.0;
        k_ing_ms[ki] = (king / 10.0) / 1000.0;
        k_dwt_ms[ki] = (kdwt / 10.0) / 1000.0;
        k_fft_ms[ki] = (kfft / 10.0) / 1000.0;
        k_nrm_ms[ki] = (knrm / 10.0) / 1000.0;
    }

    /* 6. 200-Hop Real-Time Deadline & Thermal Stress Test (Hybrid ReLU6 + Fused PIE + O(32) Selector) */
    const int d_ks[2] = {4, 52};
    double d_min[2], d_p50[2], d_p95[2], d_p99[2], d_max[2], d_mean[2], d_std[2];
    int d_missed[2];
    int64_t d_wall_us[2];
    for (int di = 0; di < 2; di++) {
        int K = d_ks[di];
        csi_ring_fe_warmup(g_stream_iq, g_feat_ring);
        int64_t tw_start = esp_timer_get_time();
        for (int h = 0; h < N_DEADLINE_HOPS; h++) {
            const int8_t *hop_ptr = g_stream_iq + (950 + (h % 10) * 32) * 104;
            int64_t t0 = esp_timer_get_time();
            bench_subcarrier_selector_us(K, sel_sc);
            if (K == 52) {
                csi_ring_fe_push_hop32(hop_ptr, g_feat_ring, &rprof);
            } else {
                csi_ring_fe_push_hop32_subset(hop_ptr, sel_sc, K, g_feat_ring, &rprof);
            }
            csi_net_forward_int8_pie_hybrid(g_feat_ring, log_hyb_f, &infp_hybf, 1);
            g_hop_us[h] = (uint32_t)(esp_timer_get_time() - t0);
        }
        d_wall_us[di] = esp_timer_get_time() - tw_start;
        compute_hop_stats(g_hop_us, N_DEADLINE_HOPS,
                          &d_min[di], &d_p50[di], &d_p95[di], &d_p99[di],
                          &d_max[di], &d_mean[di], &d_std[di], &d_missed[di]);
        if (tsens_ok) {
            if (di == 0) temperature_sensor_get_celsius(tsens, &temp_k4_c);
            else         temperature_sensor_get_celsius(tsens, &temp_k52_c);
        }
    }

    size_t dram_total = heap_caps_get_total_size(MALLOC_CAP_INTERNAL);
    size_t dram_free  = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t dram_min   = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t psram_min  = heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM);

    printf("\nRING_BENCH_JSON_BEGIN\n");
    printf("{\n");
    printf("  \"chip\": \"ESP32-S3_rev%d\",\n", ci.revision);
    printf("  \"total_internal_dram_bytes\": %u,\n", (unsigned)dram_total);
    printf("  \"free_internal_dram_bytes\": %u,\n", (unsigned)dram_free);
    printf("  \"min_free_internal_dram_bytes\": %u,\n", (unsigned)dram_min);
    printf("  \"peak_used_internal_dram_bytes\": %u,\n", (unsigned)(dram_total - dram_min));
    printf("  \"free_psram_bytes\": %u,\n", (unsigned)psram_free);
    printf("  \"min_free_psram_bytes\": %u,\n", (unsigned)psram_min);
    printf("  \"temp_sensor_ok\": %s,\n", tsens_ok ? "true" : "false");
    printf("  \"temp_baseline_c\": %.2f,\n", temp_base_c);
    printf("  \"temp_post_k4_c\": %.2f,\n", temp_k4_c);
    printf("  \"temp_post_k52_c\": %.2f,\n", temp_k52_c);
    printf("  \"fe_batch_ms\": %.2f,\n", fe_batch_ms);
    printf("  \"fe_ring_warmup_ms\": %.2f,\n", warmup_us / 1000.0);
    printf("  \"fe_ring_hop32_ms\": %.2f,\n", fe_ring_ms);
    printf("  \"ring_breakdown_ms\": {\"ingest\": %.2f, \"dwt\": %.2f, \"fft\": %.2f, \"norm\": %.2f},\n",
           (hop_ingest_sum / 10.0) / 1000.0,
           (hop_dwt_sum / 10.0) / 1000.0,
           (hop_fft_sum / 10.0) / 1000.0,
           (hop_norm_sum / 10.0) / 1000.0);
    printf("  \"ring_speedup_x\": %.2f,\n", fe_batch_ms / fe_ring_ms);
    printf("  \"full157k_pie_ms\": %.2f,\n", full_pie_ms);
    printf("  \"dyn_breakdown_ms\": {\"s1\": %.2f, \"s2\": %.2f, \"s3\": %.2f, \"gru\": %.2f, \"cls\": %.2f},\n",
           (s1_d / 5.0) / 1000.0, (s2_d / 5.0) / 1000.0, (s3_d / 5.0) / 1000.0, (gru_d / 5.0) / 1000.0, (cls_d / 5.0) / 1000.0);
    printf("  \"hybrid_relu6_pie_ms\": %.2f,\n", (hyb_sum / 5.0) / 1000.0);
    printf("  \"hybrid_breakdown_ms\": {\"s1\": %.2f, \"s2\": %.2f, \"s3\": %.2f, \"gru\": %.2f, \"cls\": %.2f},\n",
           (s1_h / 5.0) / 1000.0, (s2_h / 5.0) / 1000.0, (s3_h / 5.0) / 1000.0, (gru_h / 5.0) / 1000.0, (cls_h / 5.0) / 1000.0);
    printf("  \"hybrid_relu6_fused_pie_ms\": %.2f,\n", (hybf_sum / 5.0) / 1000.0);
    printf("  \"hybrid_fused_breakdown_ms\": {\"s1\": %.2f, \"s2\": %.2f, \"s3\": %.2f, \"gru\": %.2f, \"cls\": %.2f},\n",
           (s1_hf / 5.0) / 1000.0, (s2_hf / 5.0) / 1000.0, (s3_hf / 5.0) / 1000.0, (gru_hf / 5.0) / 1000.0, (cls_hf / 5.0) / 1000.0);
    printf("  \"hybrid_vs_dyn_max_logit_diff\": %.6e,\n", hyb_max_diff);
    printf("  \"hybrid_fused_vs_hybrid_max_diff\": %.6e,\n", hybf_vs_hyb_diff);
    printf("  \"hybrid_argmax_match\": %s,\n", (pred_batch == pred_hyb && pred_batch == pred_hybf) ? "true" : "false");
    printf("  \"lite71k_pie_ms\": %.2f,\n", lite_pie_ms);
    printf("  \"batch_e2e_full_ms\": %.2f,\n", fe_batch_ms + full_pie_ms);
    printf("  \"streaming_e2e_full_ms\": %.2f,\n", fe_ring_ms + full_pie_ms);
    printf("  \"streaming_e2e_lite_ms\": %.2f,\n", fe_ring_ms + lite_pie_ms);
    printf("  \"fe_max_abs_diff\": %.6e,\n", fe_max_diff);
    printf("  \"fe_mean_abs_diff\": %.6e,\n", fe_mean_diff);
    printf("  \"ch_mean_abs_diff\": [%.6e, %.6e, %.6e, %.6e, %.6e, %.6e, %.6e, %.6e],\n",
           ch_mean_diff[0], ch_mean_diff[1], ch_mean_diff[2], ch_mean_diff[3],
           ch_mean_diff[4], ch_mean_diff[5], ch_mean_diff[6], ch_mean_diff[7]);
    printf("  \"ch_max_abs_diff\": [%.6e, %.6e, %.6e, %.6e, %.6e, %.6e, %.6e, %.6e],\n",
           ch_max_diff[0], ch_max_diff[1], ch_max_diff[2], ch_max_diff[3],
           ch_max_diff[4], ch_max_diff[5], ch_max_diff[6], ch_max_diff[7]);
    printf("  \"logit_max_abs_diff\": %.6e,\n", logit_max_diff);
    printf("  \"pred_batch\": %d,\n", pred_batch);
    printf("  \"pred_ring\": %d,\n", pred_ring);
    printf("  \"argmax_match\": %s,\n", (pred_batch == pred_ring) ? "true" : "false");
    printf("  \"selector_params\": 1761,\n");
    printf("  \"k_sweep_ms\": {\n");
    for (int ki = 0; ki < 4; ki++) {
        printf("    \"%d\": {\"selector_ms\": %.2f, \"ring_dsp_ms\": %.2f, \"ingest_ms\": %.2f, \"dwt_ms\": %.2f, \"fft_ms\": %.2f, \"norm_ms\": %.2f, \"streaming_e2e_full_ms\": %.2f, \"streaming_e2e_lite_ms\": %.2f, \"streaming_e2e_full_with_sel_ms\": %.2f, \"streaming_e2e_lite_with_sel_ms\": %.2f}%s\n",
               ks[ki], sel_ms[ki], k_dsp_ms[ki], k_ing_ms[ki], k_dwt_ms[ki], k_fft_ms[ki], k_nrm_ms[ki],
               k_dsp_ms[ki] + full_pie_ms, k_dsp_ms[ki] + lite_pie_ms,
               k_dsp_ms[ki] + full_pie_ms + sel_ms[ki], k_dsp_ms[ki] + lite_pie_ms + sel_ms[ki],
               (ki < 3) ? "," : "");
    }
    printf("  },\n");
    printf("  \"deadline_200hops_hybrid_fused_pie\": {\n");
    for (int di = 0; di < 2; di++) {
        printf("    \"%d\": {\"n_hops\": %d, \"wall_s\": %.2f, \"min_ms\": %.2f, \"p50_ms\": %.2f, \"p95_ms\": %.2f, \"p99_ms\": %.2f, \"max_ms\": %.2f, \"mean_ms\": %.2f, \"std_ms\": %.2f, \"missed_320ms\": %d}%s\n",
               d_ks[di], N_DEADLINE_HOPS, d_wall_us[di] / 1e6,
               d_min[di], d_p50[di], d_p95[di], d_p99[di], d_max[di],
               d_mean[di], d_std[di], d_missed[di], (di == 0) ? "," : "");
    }
    printf("  }\n");
    printf("}\n");
    printf("RING_BENCH_JSON_END\n");
    fflush(stdout);

    while (1) vTaskDelay(pdMS_TO_TICKS(1000));
}
