#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "nvs_flash.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "driver/usb_serial_jtag.h"
#include "lwip/sockets.h"

#define AP_SSID   "AbdoWHAR_S3_TX"
#define AP_PASS   "abdowhar2026"
#define UDP_PORT  5555

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    uint64_t tx_us;
} probe_pkt_t;

typedef struct __attribute__((packed)) {
    uint8_t  sync0;     /* 0xAA */
    uint8_t  sync1;     /* 0x55 */
    uint32_t csi_seq;
    uint32_t udp_seq;
    uint64_t rx_us;
    int8_t   rssi;
    uint8_t  sig_mode;
    uint16_t q_drop;
    int8_t   iq[104];   /* 52 active subcarriers [Im, Re] */
    uint16_t crc16;
} bin_csi_frame_t;      /* Exactly 128 bytes */

static uint8_t s_ap_bssid[6] = {0};
static volatile int s_has_bssid = 0;
static volatile uint32_t s_csi_seq = 0;
static volatile uint32_t s_last_udp_seq = 0;
static volatile uint16_t s_q_drop = 0;
static QueueHandle_t s_q = NULL;

static uint16_t crc16_ccitt(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

static void IRAM_ATTR csi_rx_cb(void *ctx, wifi_csi_info_t *info) {
    (void)ctx;
    if (!info || !info->buf || !s_has_bssid) return;
    if (memcmp(info->mac, s_ap_bssid, 6) != 0) return;
    if (info->len < 128) return;

    bin_csi_frame_t f;
    f.sync0 = 0xAA;
    f.sync1 = 0x55;
    f.csi_seq = ++s_csi_seq;
    f.udp_seq = s_last_udp_seq;
    f.rx_us = (uint64_t)esp_timer_get_time();
    f.rssi = (int8_t)info->rx_ctrl.rssi;
    f.sig_mode = (uint8_t)info->rx_ctrl.sig_mode;
    f.q_drop = s_q_drop;

    /* Extract 52 active HT20 subcarriers from 64-subcarrier L-LTF/HT-LTF buffer:
     * indices 6..31 (26 subcarriers) and 33..58 (26 subcarriers) = 52 pairs = 104 bytes */
    const int8_t *b = info->buf;
    memcpy(&f.iq[0],  b + 6 * 2,  26 * 2);
    memcpy(&f.iq[52], b + 33 * 2, 26 * 2);

    f.crc16 = crc16_ccitt(((const uint8_t *)&f) + 2, sizeof(bin_csi_frame_t) - 4);

    BaseType_t woken = pdFALSE;
    if (xQueueSendFromISR(s_q, &f, &woken) != pdTRUE) {
        s_q_drop++;
    }
    if (woken) portYIELD_FROM_ISR();
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data) {
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        s_has_bssid = 0;
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        wifi_ap_record_t ap;
        if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
            memcpy(s_ap_bssid, ap.bssid, 6);
            s_has_bssid = 1;
        }
    }
}

static void udp_rx_task(void *arg) {
    (void)arg;
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(UDP_PORT);
    addr.sin_addr.s_addr = INADDR_ANY;
    bind(sock, (struct sockaddr *)&addr, sizeof(addr));

    probe_pkt_t pkt;
    while (1) {
        int r = recvfrom(sock, &pkt, sizeof(pkt), 0, NULL, NULL);
        if (r == (int)sizeof(pkt) && pkt.magic == 0x53335458u) {
            s_last_udp_seq = pkt.seq;
        }
    }
}

static void usb_tx_task(void *arg) {
    (void)arg;
    bin_csi_frame_t f;
    while (1) {
        if (xQueueReceive(s_q, &f, portMAX_DELAY) == pdTRUE) {
            usb_serial_jtag_write_bytes((const char *)&f, sizeof(f), pdMS_TO_TICKS(2));
        }
    }
}

void app_main(void) {
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }

    usb_serial_jtag_driver_config_t ucfg = {
        .rx_buffer_size = 1024,
        .tx_buffer_size = 16384,
    };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&ucfg));

    s_q = xQueueCreate(512, sizeof(bin_csi_frame_t));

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

    xTaskCreatePinnedToCore(udp_rx_task, "udp_rx", 4096, NULL, 9, NULL, 0);
    xTaskCreatePinnedToCore(usb_tx_task, "usb_tx", 4096, NULL, 10, NULL, 1);
}
