#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "nvs_flash.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "lwip/sockets.h"

#define AP_SSID      "AbdoWHAR_S3_TX"
#define AP_PASS      "abdowhar2026"
#define AP_CHANNEL   6
#define UDP_PORT     5555
#define PROBE_HZ     100

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    uint64_t tx_us;
} probe_pkt_t;

static volatile uint32_t s_sta_ip = 0;
static SemaphoreHandle_t s_tick_sem = NULL;

static void IRAM_ATTR tick_cb(void *arg) {
    (void)arg;
    BaseType_t woken = pdFALSE;
    xSemaphoreGiveFromISR(s_tick_sem, &woken);
    if (woken) portYIELD_FROM_ISR();
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data) {
    (void)arg;
    if (base == IP_EVENT && id == IP_EVENT_AP_STAIPASSIGNED) {
        ip_event_ap_staipassigned_t *ev = (ip_event_ap_staipassigned_t *)data;
        s_sta_ip = ev->ip.addr;
        printf("[TX] STA connected, IP=" IPSTR "\n", IP2STR(&ev->ip));
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STADISCONNECTED) {
        s_sta_ip = 0;
        printf("[TX] STA disconnected\n");
    }
}

static void tx_task(void *arg) {
    (void)arg;
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    int tos = 0xE0; /* AC_VO: zero aggregation, lowest latency */
    setsockopt(sock, IPPROTO_IP, IP_TOS, &tos, sizeof(tos));

    uint32_t seq = 0, sent = 0, errs = 0;
    int64_t last_log = esp_timer_get_time();

    while (1) {
        xSemaphoreTake(s_tick_sem, portMAX_DELAY);
        uint32_t dst_ip = s_sta_ip;
        if (dst_ip == 0) continue;

        struct sockaddr_in dst = {0};
        dst.sin_family = AF_INET;
        dst.sin_port = htons(UDP_PORT);
        dst.sin_addr.s_addr = dst_ip;

        probe_pkt_t pkt = {
            .magic = 0x53335458u,
            .seq = ++seq,
            .tx_us = (uint64_t)esp_timer_get_time(),
        };
        int r = sendto(sock, &pkt, sizeof(pkt), 0, (struct sockaddr *)&dst, sizeof(dst));
        if (r == (int)sizeof(pkt)) sent++;
        else errs++;

        int64_t now = esp_timer_get_time();
        if (now - last_log >= 5000000LL) {
            printf("[TX] seq=%lu sent=%lu err=%lu\n", (unsigned long)seq, (unsigned long)sent, (unsigned long)errs);
            fflush(stdout);
            last_log = now;
        }
    }
}

void app_main(void) {
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_AP_STAIPASSIGNED, &wifi_event_handler, NULL));

    wifi_config_t ap_cfg = {0};
    strcpy((char *)ap_cfg.ap.ssid, AP_SSID);
    strcpy((char *)ap_cfg.ap.password, AP_PASS);
    ap_cfg.ap.ssid_len = strlen(AP_SSID);
    ap_cfg.ap.channel = AP_CHANNEL;
    ap_cfg.ap.max_connection = 2;
    ap_cfg.ap.authmode = WIFI_AUTH_WPA2_PSK;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_AP, WIFI_BW20));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_config_80211_tx_rate(WIFI_IF_AP, WIFI_PHY_RATE_MCS0_LGI);

    uint8_t mac[6];
    esp_wifi_get_mac(WIFI_IF_AP, mac);
    printf("[TX] SoftAP '%s' Ch=%d HT20 MCS0 MAC=%02x:%02x:%02x:%02x:%02x:%02x READY (100 Hz)\n",
           AP_SSID, AP_CHANNEL, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);

    s_tick_sem = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(tx_task, "tx_task", 4096, NULL, 10, NULL, 1);

    esp_timer_handle_t tm;
    esp_timer_create_args_t targs = { .callback = tick_cb, .name = "csi_100hz" };
    ESP_ERROR_CHECK(esp_timer_create(&targs, &tm));
    ESP_ERROR_CHECK(esp_timer_start_periodic(tm, 1000000 / PROBE_HZ));
}
