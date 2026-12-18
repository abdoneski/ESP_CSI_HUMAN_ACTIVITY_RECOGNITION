#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "nvs_flash.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "lwip/sockets.h"
#include "csi_opt_kernels.h"

#define AP_SSID              "AbdoWHAR_S3_TX"
#define AP_PASS              "abdowhar2026"
#define UDP_PORT             5555

#define CSI_WINDOW_FRAMES    950
#define CSI_SUBCARRIERS      52
#define CSI_BYTES_PER_FRAME  104
#define CSI_QUEUE_LEN        128
#define INFER_STRIDE_FRAMES  100   /* ~1.0 s update stride at 100 Hz */
#define MOTION_WIN_FRAMES    200   /* ~2.0 s window for idle/motion gate */
#define MOTION_STD_THRESH    1.20f /* Mean temporal amplitude SD threshold */
#define FALL_CLASS_IDX       1
#define FALL_PROB_THRESH     0.65f

static const char *kClassNames[7] = {
    "run", "fall", "walk", "turn", "jump", "squat", "arm_wave"
};

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    uint64_t tx_us;
} probe_pkt_t;

typedef struct {
    int8_t  iq[CSI_BYTES_PER_FRAME]; /* 52 subcarriers [Im, Re] */
    int8_t  rssi;
    uint8_t pad[3];
} csi_pkt_t;

/*PSRAMS buffers for 9.5 s rolling capture, inference snapshot, and 8x33x28 tensor */
EXT_RAM_BSS_ATTR static int8_t g_ring_iq[CSI_WINDOW_FRAMES * CSI_BYTES_PER_FRAME];
EXT_RAM_BSS_ATTR static int8_t g_snap_iq[CSI_WINDOW_FRAMES * CSI_BYTES_PER_FRAME];
EXT_RAM_BSS_ATTR static float  g_feat[8 * 33 * 28];

static uint8_t           s_ap_bssid[6] = {0};
static volatile bool     s_has_bssid   = false;
static volatile uint32_t s_q_drop      = 0;
static volatile uint32_t s_total_frames = 0;
static volatile uint32_t s_write_idx   = 0;
static volatile float    s_rssi_ema    = -50.0f;

static QueueHandle_t     s_csi_q       = NULL;
static SemaphoreHandle_t s_ring_mux    = NULL;

static void IRAM_ATTR csi_rx_cb(void *ctx, wifi_csi_info_t *info) {
    (void)ctx;
    if (!info || !info->buf || !s_has_bssid) return;
    if (memcmp(info->mac, s_ap_bssid, 6) != 0) return;
    if (info->len < 128) return;

    csi_pkt_t pkt;
    pkt.rssi = (int8_t)info->rx_ctrl.rssi;
    pkt.pad[0] = pkt.pad[1] = pkt.pad[2] = 0;

    /* Extract 52 active HT20 subcarriers from L-LTF/HT-LTF: indices 6..31 & 33..58 */
    const int8_t *b = info->buf;
    memcpy(&pkt.iq[0],  b + 6 * 2,  26 * 2);
    memcpy(&pkt.iq[52], b + 33 * 2, 26 * 2);

    BaseType_t woken = pdFALSE;
    if (xQueueSendFromISR(s_csi_q, &pkt, &woken) != pdTRUE) {
        s_q_drop++;
    }
    if (woken) portYIELD_FROM_ISR();
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data) {
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        s_has_bssid = false;
        printf("[WIFI] Disconnected from %s, reconnecting...\n", AP_SSID);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        wifi_ap_record_t ap;
        if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
            memcpy(s_ap_bssid, ap.bssid, 6);
            s_has_bssid = true;
            printf("[WIFI] Connected to %s (ch=%u, rssi=%d dBm)\n",
                   AP_SSID, ap.primary, ap.rssi);
        }
    }
}

static void udp_rx_task(void *arg) {
    (void)arg;
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock < 0) {
        printf("[ERR] udp_rx socket failed\n");
        vTaskDelete(NULL);
        return;
    }
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(UDP_PORT);
    addr.sin_addr.s_addr = INADDR_ANY;
    bind(sock, (struct sockaddr *)&addr, sizeof(addr));

    probe_pkt_t pkt;
    while (1) {
        (void)recvfrom(sock, &pkt, sizeof(pkt), 0, NULL, NULL);
    }
}

static void csi_ingest_task(void *arg) {
    (void)arg;
    csi_pkt_t pkt;
    while (1) {
        if (xQueueReceive(s_csi_q, &pkt, portMAX_DELAY) == pdTRUE) {
            xSemaphoreTake(s_ring_mux, portMAX_DELAY);
            uint32_t widx = s_write_idx;
            memcpy(g_ring_iq + (size_t)widx * CSI_BYTES_PER_FRAME, pkt.iq, CSI_BYTES_PER_FRAME);
            widx++;
            if (widx >= CSI_WINDOW_FRAMES) widx = 0;
            s_write_idx = widx;
            s_total_frames++;
            s_rssi_ema = (s_total_frames == 1)
                             ? (float)pkt.rssi
                             : (0.95f * s_rssi_ema + 0.05f * (float)pkt.rssi);
            xSemaphoreGive(s_ring_mux);
        }
    }
}

/* Compute mean temporal amplitude SD across 52 subcarriers on the newest W frames */
static float compute_motion_energy(const int8_t *snap_950x104, int tail_frames) {
    int start_t = CSI_WINDOW_FRAMES - tail_frames;
    if (start_t < 0) start_t = 0;
    int count = CSI_WINDOW_FRAMES - start_t;
    const float inv_n = 1.0f / (float)count;

    float sd_sum = 0.0f;
    for (int sc = 0; sc < CSI_SUBCARRIERS; sc++) {
        float sum = 0.0f, sum_sq = 0.0f;
        for (int t = start_t; t < CSI_WINDOW_FRAMES; t++) {
            float im = (float)snap_950x104[t * CSI_BYTES_PER_FRAME + sc * 2];
            float re = (float)snap_950x104[t * CSI_BYTES_PER_FRAME + sc * 2 + 1];
            float a = sqrtf(re * re + im * im);
            sum += a;
            sum_sq += a * a;
        }
        float mean = sum * inv_n;
        float var = sum_sq * inv_n - mean * mean;
        if (var < 0.0f) var = 0.0f;
        sd_sum += sqrtf(var);
    }
    return sd_sum / (float)CSI_SUBCARRIERS;
}

static void softmax_7(const float *logits, float *probs) {
    float m = logits[0];
    for (int i = 1; i < 7; i++) {
        if (logits[i] > m) m = logits[i];
    }
    float s = 0.0f;
    for (int i = 0; i < 7; i++) {
        probs[i] = expf(logits[i] - m);
        s += probs[i];
    }
    float inv_s = 1.0f / (s + 1e-12f);
    for (int i = 0; i < 7; i++) probs[i] *= inv_s;
}

static void infer_task(void *arg) {
    (void)arg;
    int64_t t_boot_us = esp_timer_get_time();
    uint32_t prev_frames = 0;
    int64_t prev_log_us = t_boot_us;

    /* 1. Warmup until full 950-frame (9.5 s) buffer is filled */
    while (s_total_frames < CSI_WINDOW_FRAMES) {
        vTaskDelay(pdMS_TO_TICKS(1000));
        int64_t now = esp_timer_get_time();
        uint32_t cur = s_total_frames;
        double dt = (double)(now - prev_log_us) / 1e6;
        double pps = (dt > 0.0) ? ((double)(cur - prev_frames) / dt) : 0.0;
        prev_frames = cur;
        prev_log_us = now;
        printf("[WARMUP] %lu / %d frames | rx=%.1f pps | rssi=%.1f dBm | q_drop=%lu\n",
               (unsigned long)cur, CSI_WINDOW_FRAMES, pps, (double)s_rssi_ema, (unsigned long)s_q_drop);
        fflush(stdout);
    }

    printf("\n[READY] Full 950-frame window filled! Running live DSP + PIE SIMD inference...\n\n");
    fflush(stdout);

    uint32_t last_infer_frame = s_total_frames - INFER_STRIDE_FRAMES;
    int consec_falls = 0;
    uint32_t win_id = 0;

    while (1) {
        uint32_t cur_frames = s_total_frames;
        if ((cur_frames - last_infer_frame) < INFER_STRIDE_FRAMES) {
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }

        int64_t t_loop0 = esp_timer_get_time();
        double dt = (double)(t_loop0 - prev_log_us) / 1e6;
        double pps = (dt > 0.0) ? ((double)(cur_frames - prev_frames) / dt) : 0.0;
        prev_frames = cur_frames;
        prev_log_us = t_loop0;
        last_infer_frame = cur_frames;

        /* 2. Snapshot 950 frames chronologically into g_snap_iq */
        xSemaphoreTake(s_ring_mux, portMAX_DELAY);
        uint32_t widx = s_write_idx;
        float rssi_now = s_rssi_ema;
        uint32_t drops_now = s_q_drop;
        if (widx == 0) {
            memcpy(g_snap_iq, g_ring_iq, sizeof(g_snap_iq));
        } else {
            size_t tail_bytes = (size_t)(CSI_WINDOW_FRAMES - widx) * CSI_BYTES_PER_FRAME;
            size_t head_bytes = (size_t)widx * CSI_BYTES_PER_FRAME;
            memcpy(g_snap_iq, g_ring_iq + head_bytes, tail_bytes);
            memcpy(g_snap_iq + tail_bytes, g_ring_iq, head_bytes);
        }
        xSemaphoreGive(s_ring_mux);

        /* 3. Energy gate + 8-ch Paired-Real FFT + PIE SIMD INT8 inference */
        float motion_std = compute_motion_energy(g_snap_iq, MOTION_WIN_FRAMES);
        bool is_active = (motion_std >= MOTION_STD_THRESH);

        fe_profile_t fep = {0};
        infer_profile_t infp = {0};
        float logits[7], probs[7];

        csi_extract_features_opt(g_snap_iq, g_feat, &fep);
        csi_net_forward_int8_pie(g_feat, logits, &infp);
        softmax_7(logits, probs);

        int top1 = 0, top2 = 1;
        if (probs[1] > probs[0]) { top1 = 1; top2 = 0; }
        for (int i = 2; i < 7; i++) {
            if (probs[i] > probs[top1]) {
                top2 = top1;
                top1 = i;
            } else if (probs[i] > probs[top2]) {
                top2 = i;
            }
        }

        if (is_active && top1 == FALL_CLASS_IDX && probs[FALL_CLASS_IDX] >= FALL_PROB_THRESH) {
            consec_falls++;
        } else {
            consec_falls = 0;
        }

        win_id++;
        double dsp_ms = (double)fep.t_total_us / 1000.0;
        double nn_ms  = (double)infp.t_total_us / 1000.0;

        printf("[LIVE #%04lu] STATE=%-6s | PRED=%-8s (%.1f%%) | 2nd=%-8s (%.1f%%) | motion=%.2f | DSP=%.1fms NN=%.1fms | rx=%.1fpps rssi=%.1fdBm drop=%lu\n",
               (unsigned long)win_id,
               is_active ? "ACTIVE" : "IDLE",
               kClassNames[top1], (double)(probs[top1] * 100.0f),
               kClassNames[top2], (double)(probs[top2] * 100.0f),
               (double)motion_std, dsp_ms, nn_ms, pps, (double)rssi_now, (unsigned long)drops_now);

        if (consec_falls >= 1) {
            printf(">>> [FALL ALERT%s] prob=%.1f%% | motion_sd=%.2f | window #%lu\n",
                   (consec_falls >= 2) ? " - CONFIRMED" : "",
                   (double)(probs[FALL_CLASS_IDX] * 100.0f),
                   (double)motion_std,
                   (unsigned long)win_id);
        }
        fflush(stdout);
    }
}

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(400));

    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }

    s_csi_q = xQueueCreate(CSI_QUEUE_LEN, sizeof(csi_pkt_t));
    s_ring_mux = xSemaphoreCreateMutex();
    if (!s_csi_q || !s_ring_mux) {
        printf("[FATAL] Queue/Mutex creation failed\n");
        abort();
    }

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL));

    wifi_config_t sta_cfg = {0};
    strcpy((char *)sta_cfg.sta.ssid, AP_SSID);
    strcpy((char *)sta_cfg.sta.password, AP_PASS);

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_start());

    wifi_csi_config_t csi_cfg = {
        .lltf_en = true,
        .htltf_en = true,
        .stbc_htltf2_en = false,
        .ltf_merge_en = true,
        .channel_filter_en = false,
        .manu_scale = false,
        .shift = false,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    /* Initialize PIE SIMD packed weights AFTER Wi-Fi buffers are allocated */
    csi_opt_init();

    esp_chip_info_t ci;
    esp_chip_info(&ci);
    printf("\n==============================================================\n");
    printf(" ESP32-S3 LIVE FULL-BAND (52-SC) CSI ACTIVITY RECOGNITION\n");
    printf("==============================================================\n");
    printf(" Chip       : ESP32-S3 rev v%d.%d (240 MHz + PIE SIMD)\n", ci.revision / 100, ci.revision % 100);
    printf(" Free DRAM  : %u bytes (largest block %u)\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    printf(" Free PSRAM : %u bytes\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    printf(" Target AP  : %s (UDP:%d, 52 subcarriers @ 100 Hz)\n", AP_SSID, UDP_PORT);
    printf(" Classes    : run, fall, walk, turn, jump, squat, arm_wave\n");
    printf(" Energy Gate: motion_std >= %.2f (tail=%d frames)\n",
           (double)MOTION_STD_THRESH, MOTION_WIN_FRAMES);
    printf("==============================================================\n\n");
    fflush(stdout);

    xTaskCreatePinnedToCore(udp_rx_task,     "udp_rx",     4096,  NULL, 8,  NULL, 0);
    xTaskCreatePinnedToCore(csi_ingest_task, "csi_ingest", 4096,  NULL, 10, NULL, 0);
    xTaskCreatePinnedToCore(infer_task,      "live_infer", 16384, NULL, 5,  NULL, 1);
}
