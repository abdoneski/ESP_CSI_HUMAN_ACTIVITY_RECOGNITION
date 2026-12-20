#pragma once
#include <stdint.h>

typedef struct {
    int64_t t_in_se_us;
    int64_t t_s1_us;
    int64_t t_s2_us;
    int64_t t_s3_us;
    int64_t t_gru_us;
    int64_t t_cls_us;
    int64_t t_total_us;
} infer_profile_t;

typedef struct {
    int64_t t_phase_us;
    int64_t t_amp_conj_us;
    int64_t t_dwt_us;
    int64_t t_fft_us;
    int64_t t_total_us;
} fe_profile_t;

typedef struct {
    int64_t t_ingest_us;
    int64_t t_dwt_us;
    int64_t t_fft_us;
    int64_t t_norm_us;
    int64_t t_total_us;
} ring_fe_profile_t;

void csi_opt_init(void);
void csi_net_forward_int8_pie(const float *input_8x33x28, float *logits_7, infer_profile_t *prof);
void csi_net_forward_int8_pie_hybrid(const float *input_8x33x28, float *logits_7, infer_profile_t *prof, int use_fused_pie);
void csi_extract_features_opt(const int8_t *raw_iq_950x104, float *out_8x33x28, fe_profile_t *prof);

/* Incremental Ring-Buffer Feature Extractor (32-packet STFT hop) */
void csi_ring_fe_init(void);
void csi_ring_fe_warmup(const int8_t *raw_iq_950x104, float *out_8x33x28);
void csi_ring_fe_push_hop32(const int8_t *new_32x104, float *out_8x33x28, ring_fe_profile_t *prof);
void csi_ring_fe_push_hop32_subset(const int8_t *new_32x104, const uint8_t *sel_sc, int K, float *out_8x33x28, ring_fe_profile_t *prof);
int64_t bench_subcarrier_selector_us(int K, uint8_t *out_sel_sc);

/* Also benchmark generic smaller variants (Lite 8-ch and ESPFiCNN 3-ch) on ESP32-S3 PIE SIMD */
int64_t bench_lite_8ch_pie_us(void);
int64_t bench_espficnn_28k_pie_us(void);
int64_t bench_espficnn_28k_fp32_us(void);
