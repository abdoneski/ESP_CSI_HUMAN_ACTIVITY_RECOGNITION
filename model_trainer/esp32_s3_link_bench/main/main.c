#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <inttypes.h>
#include <errno.h>

#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "nvs_flash.h"
#include "driver/uart.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/event_groups.h"
#include "lwip/sockets.h"

#define LINK_WIFI_SSID      "YOUR_WIFI_SSID"
#define LINK_WIFI_PASS      "YOUR_WIFI_PASSWORD"

#define PROBE_UDP_PORT      3333
#define CTRL_UDP_PORT       3334
#define PROBE_MAGIC         0xABCD1234U

#define CSI_QUEUE_LEN       64
#define CSI_FRAME_BYTES     128

typedef enum {
    EXPORT_RF_ONLY = 0,
    EXPORT_ASCII   = 1,
    EXPORT_BINARY  = 2,
} export_mode_t;

typedef struct {
    uint32_t seq;
    int64_t  ts_us;
    uint16_t len;
    int8_t   data[CSI_FRAME_BYTES];
} csi_rec_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    int64_t  tx_us;
} probe_pkt_t;

static const char *TAG = "link_bench";
static EventGroupHandle_t s_wifi_ev;
#define WIFI_CONNECTED_BIT BIT0

static QueueHandle_t s_csi_queue = NULL;
static uint8_t s_ap_bssid[6] = {0};
static bool s_has_bssid = false;
static bool s_uart_driver_ready = false;

static volatile export_mode_t s_mode = EXPORT_RF_ONLY;
static volatile uint32_t s_baud = 115200;
static volatile bool s_active = false;

static volatile uint32_t s_csi_cb_total = 0;
static volatile uint32_t s_csi_cb_ap = 0;
static volatile uint32_t s_csi_cb_ht = 0;
static volatile uint32_t s_csi_dropped_invalid = 0;
static volatile uint32_t s_csi_dropped_qfull = 0;
static volatile uint32_t s_uart_frames_sent = 0;
static volatile uint64_t s_uart_bytes_sent = 0;

static volatile uint32_t s_udp_rx_cnt = 0;
static volatile uint32_t s_udp_gaps = 0;
static volatile uint32_t s_udp_ooo = 0;
static volatile uint32_t s_udp_next_seq = 0;
static volatile bool     s_udp_first = true;
static volatile int64_t  s_udp_last_rx_us = 0;
static volatile int64_t  s_udp_max_dt_us = 0;
static volatile int64_t  s_window_start_us = 0;

static void reset_counters(void) {
    s_csi_cb_total = 0;
    s_csi_cb_ap = 0;
    s_csi_cb_ht = 0;
    s_csi_dropped_invalid = 0;
    s_csi_dropped_qfull = 0;
    s_uart_frames_sent = 0;
    s_uart_bytes_sent = 0;
    s_udp_rx_cnt = 0;
    s_udp_gaps = 0;
    s_udp_ooo = 0;
    s_udp_next_seq = 0;
    s_udp_first = true;
    s_udp_last_rx_us = 0;
    s_udp_max_dt_us = 0;
    s_window_start_us = esp_timer_get_time();
    if (s_csi_queue) {
        xQueueReset(s_csi_queue);
    }
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_ev, WIFI_CONNECTED_BIT);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)data;
        wifi_ap_record_t ap_info;
        if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
            memcpy(s_ap_bssid, ap_info.bssid, 6);
            s_has_bssid = true;
        }
        printf("[LINK_BENCH] READY IP=" IPSTR " BSSID=%02x:%02x:%02x:%02x:%02x:%02x CH=%d\n",
               IP2STR(&ev->ip_info.ip),
               s_ap_bssid[0], s_ap_bssid[1], s_ap_bssid[2],
               s_ap_bssid[3], s_ap_bssid[4], s_ap_bssid[5],
               s_has_bssid ? ap_info.primary : 0);
        fflush(stdout);
        xEventGroupSetBits(s_wifi_ev, WIFI_CONNECTED_BIT);
    }
}

static void csi_rx_callback(void *ctx, wifi_csi_info_t *info) {
    (void)ctx;
    if (!s_active) return;

    s_csi_cb_total++;
    if (!info || !info->buf || info->len == 0 || info->first_word_invalid || info->len > 512) {
        s_csi_dropped_invalid++;
        return;
    }

    bool from_ap = (!s_has_bssid || memcmp(info->mac, s_ap_bssid, 6) == 0);
    if (from_ap && info->len == CSI_FRAME_BYTES) {
        s_csi_cb_ap++;
        if (info->rx_ctrl.sig_mode == 1) {
            s_csi_cb_ht++;
        }
    }

    if (s_mode == EXPORT_RF_ONLY || !from_ap || info->len != CSI_FRAME_BYTES) {
        return;
    }

    csi_rec_t rec;
    rec.seq = s_csi_cb_ap;
    rec.ts_us = esp_timer_get_time();
    rec.len = CSI_FRAME_BYTES;
    memcpy(rec.data, info->buf, CSI_FRAME_BYTES);

    if (xQueueSend(s_csi_queue, &rec, 0) != pdTRUE) {
        s_csi_dropped_qfull++;
    }
}

static void csi_forward_task(void *arg) {
    (void)arg;
    csi_rec_t rec;
    static char linebuf[800];
    static uint8_t binbuf[2 + 4 + 8 + 2 + CSI_FRAME_BYTES + 1]; /* 145 bytes */

    for (;;) {
        if (xQueueReceive(s_csi_queue, &rec, pdMS_TO_TICKS(100)) == pdTRUE) {
            if (!s_active || s_mode == EXPORT_RF_ONLY || !s_uart_driver_ready) {
                continue;
            }
            if (s_mode == EXPORT_ASCII) {
                int pos = snprintf(linebuf, sizeof(linebuf), "CSI,%" PRId64 ",%u", rec.ts_us, (unsigned)rec.len);
                for (int i = 0; i < rec.len; i++) {
                    if (pos >= (int)sizeof(linebuf) - 8) break;
                    pos += snprintf(linebuf + pos, sizeof(linebuf) - pos, ",%d", rec.data[i]);
                }
                if (pos < (int)sizeof(linebuf) - 2) {
                    linebuf[pos++] = '\n';
                    int written = uart_write_bytes(UART_NUM_0, linebuf, pos);
                    if (written > 0) {
                        s_uart_frames_sent++;
                        s_uart_bytes_sent += (uint64_t)written;
                    }
                }
            } else if (s_mode == EXPORT_BINARY) {
                binbuf[0] = 0xAA;
                binbuf[1] = 0x55;
                memcpy(&binbuf[2], &rec.seq, 4);
                memcpy(&binbuf[6], &rec.ts_us, 8);
                memcpy(&binbuf[14], &rec.len, 2);
                memcpy(&binbuf[16], rec.data, CSI_FRAME_BYTES);
                uint8_t chk = 0;
                for (size_t i = 2; i < 16 + CSI_FRAME_BYTES; i++) {
                    chk ^= binbuf[i];
                }
                binbuf[16 + CSI_FRAME_BYTES] = chk;
                int written = uart_write_bytes(UART_NUM_0, (const char *)binbuf, sizeof(binbuf));
                if (written == (int)sizeof(binbuf)) {
                    s_uart_frames_sent++;
                    s_uart_bytes_sent += (uint64_t)written;
                }
            }
        }
    }
}

static void probe_rx_task(void *arg) {
    (void)arg;
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    struct sockaddr_in addr = { 0 };
    addr.sin_family = AF_INET;
    addr.sin_port = htons(PROBE_UDP_PORT);
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    bind(sock, (struct sockaddr *)&addr, sizeof(addr));

    probe_pkt_t pkt;
    for (;;) {
        int r = recvfrom(sock, &pkt, sizeof(pkt), 0, NULL, NULL);
        if (r >= (int)sizeof(probe_pkt_t) && pkt.magic == PROBE_MAGIC && s_active) {
            int64_t now_us = esp_timer_get_time();
            s_udp_rx_cnt++;
            if (s_udp_first) {
                s_udp_first = false;
                s_udp_next_seq = pkt.seq + 1;
            } else {
                int64_t dt = now_us - s_udp_last_rx_us;
                if (dt > s_udp_max_dt_us) s_udp_max_dt_us = dt;
                if (pkt.seq > s_udp_next_seq) {
                    s_udp_gaps += (pkt.seq - s_udp_next_seq);
                    s_udp_next_seq = pkt.seq + 1;
                } else if (pkt.seq == s_udp_next_seq) {
                    s_udp_next_seq++;
                } else {
                    s_udp_ooo++;
                }
            }
            s_udp_last_rx_us = now_us;
        }
    }
}

static void ctrl_udp_task(void *arg) {
    (void)arg;
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    struct sockaddr_in addr = { 0 };
    addr.sin_family = AF_INET;
    addr.sin_port = htons(CTRL_UDP_PORT);
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    bind(sock, (struct sockaddr *)&addr, sizeof(addr));

    char rxbuf[256];
    char txbuf[512];
    struct sockaddr_in src;
    socklen_t srclen;

    for (;;) {
        srclen = sizeof(src);
        int n = recvfrom(sock, rxbuf, sizeof(rxbuf) - 1, 0, (struct sockaddr *)&src, &srclen);
        if (n <= 0) continue;
        rxbuf[n] = '\0';

        if (strncmp(rxbuf, "START ", 6) == 0) {
            char mstr[16] = "RF";
            uint32_t baud = 115200;
            sscanf(rxbuf + 6, "%15s %" SCNu32, mstr, &baud);

            s_active = false;
            if (s_uart_driver_ready) {
                uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(500));
            }
            reset_counters();
            if (strcmp(mstr, "ASCII") == 0) s_mode = EXPORT_ASCII;
            else if (strcmp(mstr, "BINARY") == 0) s_mode = EXPORT_BINARY;
            else s_mode = EXPORT_RF_ONLY;

            if (s_uart_driver_ready && baud != s_baud) {
                uart_set_baudrate(UART_NUM_0, baud);
                s_baud = baud;
            }
            esp_log_level_set("*", (s_mode == EXPORT_RF_ONLY) ? ESP_LOG_WARN : ESP_LOG_NONE);
            s_window_start_us = esp_timer_get_time();
            s_active = true;
            snprintf(txbuf, sizeof(txbuf), "{\"ok\":true,\"mode\":\"%s\",\"baud\":%" PRIu32 "}", mstr, s_baud);
            sendto(sock, txbuf, strlen(txbuf), 0, (struct sockaddr *)&src, srclen);
        } else if (strncmp(rxbuf, "STOP", 4) == 0) {
            s_active = false;
            if (s_uart_driver_ready) {
                uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(500));
            }
            int64_t elapsed_us = esp_timer_get_time() - s_window_start_us;
            snprintf(txbuf, sizeof(txbuf),
                     "{\"elapsed_s\":%.3f,\"udp_rx\":%" PRIu32 ",\"udp_gaps\":%" PRIu32
                     ",\"udp_ooo\":%" PRIu32 ",\"udp_max_dt_ms\":%.2f"
                     ",\"csi_total\":%" PRIu32 ",\"csi_ap\":%" PRIu32 ",\"csi_ht\":%" PRIu32
                     ",\"csi_invalid\":%" PRIu32 ",\"qfull_drops\":%" PRIu32
                     ",\"uart_frames\":%" PRIu32 ",\"uart_bytes\":%" PRIu64
                     ",\"min_heap\":%" PRIu32 "}",
                     elapsed_us / 1e6,
                     s_udp_rx_cnt, s_udp_gaps, s_udp_ooo, s_udp_max_dt_us / 1000.0,
                     s_csi_cb_total, s_csi_cb_ap, s_csi_cb_ht,
                     s_csi_dropped_invalid, s_csi_dropped_qfull,
                     s_uart_frames_sent, s_uart_bytes_sent,
                     (uint32_t)esp_get_minimum_free_heap_size());
            sendto(sock, txbuf, strlen(txbuf), 0, (struct sockaddr *)&src, srclen);
        } else if (strncmp(rxbuf, "STATS", 5) == 0) {
            int64_t elapsed_us = esp_timer_get_time() - s_window_start_us;
            snprintf(txbuf, sizeof(txbuf),
                     "{\"elapsed_s\":%.3f,\"udp_rx\":%" PRIu32 ",\"udp_gaps\":%" PRIu32
                     ",\"csi_ap\":%" PRIu32 ",\"csi_ht\":%" PRIu32
                     ",\"qfull_drops\":%" PRIu32 ",\"uart_frames\":%" PRIu32 "}",
                     elapsed_us / 1e6, s_udp_rx_cnt, s_udp_gaps,
                     s_csi_cb_ap, s_csi_cb_ht, s_csi_dropped_qfull, s_uart_frames_sent);
            sendto(sock, txbuf, strlen(txbuf), 0, (struct sockaddr *)&src, srclen);
        }
    }
}

void app_main(void) {
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    s_wifi_ev = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    wifi_config_t wcfg = { 0 };
    strncpy((char *)wcfg.sta.ssid, LINK_WIFI_SSID, sizeof(wcfg.sta.ssid) - 1);
    strncpy((char *)wcfg.sta.password, LINK_WIFI_PASS, sizeof(wcfg.sta.password) - 1);
    wcfg.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wcfg));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW20));

    xEventGroupWaitBits(s_wifi_ev, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, portMAX_DELAY);

    s_csi_queue = xQueueCreate(CSI_QUEUE_LEN, sizeof(csi_rec_t));
    assert(s_csi_queue != NULL);

    /* Install UART driver after WiFi IP banner prints so runtime baud switching & streaming work cleanly */
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 2048, 8192, 0, NULL, 0));
    s_uart_driver_ready = true;

    wifi_csi_config_t csi_cfg = {
        .lltf_en = true,
        .htltf_en = false,
        .stbc_htltf2_en = false,
        .ltf_merge_en = true,
        .channel_filter_en = true,
        .manu_scale = false,
        .shift = 0,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(csi_rx_callback, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    xTaskCreatePinnedToCore(csi_forward_task, "csi_fwd", 4096, NULL, configMAX_PRIORITIES - 3, NULL, 1);
    xTaskCreatePinnedToCore(probe_rx_task, "probe_rx", 4096, NULL, 6, NULL, 0);
    xTaskCreatePinnedToCore(ctrl_udp_task, "ctrl_udp", 4096, NULL, 5, NULL, 1);

    ESP_LOGI(TAG, "Link benchmark firmware initialized and waiting for UDP START commands on port %d", CTRL_UDP_PORT);
}
