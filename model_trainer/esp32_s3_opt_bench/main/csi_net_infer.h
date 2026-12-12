#ifndef CSI_NET_INFER_H
#define CSI_NET_INFER_H

#include <stdint.h>

#define CSI_NET_IN_C     8
#define CSI_NET_IN_H     33
#define CSI_NET_IN_W     28
#define CSI_NET_CLASSES  7

/* Forward pass using FP32 folded weights (baseline embedded accuracy check) */
void csi_net_forward_fp32(const float *input_8x33x28, float *logits_7);

/* Forward pass using INT8 quantized weights + float32 scales (dynamic INT8 MACs) */
void csi_net_forward_int8(const float *input_8x33x28, float *logits_7);

/* Benchmark physical feature preprocessing kernels on raw 950x52 CSI:
 * computes amplitude, phase unwrapping & linear detrend, conj-product, and 64-pt FFT/STFT */
void csi_extract_features_c(const int8_t *raw_iq_950x104, float *out_8x33x28);

#endif
