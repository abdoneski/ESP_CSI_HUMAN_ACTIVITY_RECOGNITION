#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_attr.h"
#include "esp_chip_info.h"
#include "esp_psram.h"
#include "driver/uart.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "csi_net_infer.h"

#define TENSOR_FLOATS (8 * 33 * 28)
#define TENSOR_BYTES  (TENSOR_FLOATS * 4)

EXT_RAM_BSS_ATTR static float s_tensor[TENSOR_FLOATS];

static bool uart_read_exact(uint8_t *dst, size_t n, int timeout_ms) {
    size_t got = 0;
    int64_t deadline = esp_timer_get_time() + (int64_t)timeout_ms * 1000LL;
    while (got < n) {
        int64_t rem_ms = (deadline - esp_timer_get_time()) / 1000LL;
        if (rem_ms <= 0) return false;
        int r = uart_read_bytes(UART_NUM_0, dst + got, n - got, pdMS_TO_TICKS(rem_ms > 200 ? 200 : rem_ms));
        if (r > 0) got += (size_t)r;
    }
    return true;
}

void app_main(void) {
    esp_chip_info_t ci;
    esp_chip_info(&ci);
    printf("[ONCHIP_EVAL] Chip=ESP32-S3_rev%u PSRAM=%u READY_921600\n",
           ci.revision, (unsigned)esp_psram_get_size());
    fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(100));

    esp_log_level_set("*", ESP_LOG_NONE);
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 65536, 4096, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0, 921600));
    uart_flush_input(UART_NUM_0);

    char outbuf[512];
    uint8_t b = 0;
    for (;;) {
        /* Sync on 0xAA 0x55 */
        int r = uart_read_bytes(UART_NUM_0, &b, 1, pdMS_TO_TICKS(500));
        if (r != 1 || b != 0xAA) continue;
        if (!uart_read_exact(&b, 1, 500) || b != 0x55) continue;

        uint16_t idx = 0;
        uint32_t rx_chk = 0;
        if (!uart_read_exact((uint8_t *)&idx, 2, 1000)) continue;
        if (!uart_read_exact((uint8_t *)s_tensor, TENSOR_BYTES, 5000)) continue;
        if (!uart_read_exact((uint8_t *)&rx_chk, 4, 1000)) continue;

        const uint32_t *words = (const uint32_t *)s_tensor;
        uint32_t calc_chk = 0;
        for (int i = 0; i < TENSOR_FLOATS; i++) calc_chk ^= words[i];
        if (calc_chk != rx_chk) {
            int n = snprintf(outbuf, sizeof(outbuf), "{\"idx\":%u,\"err\":\"chk\"}\n", (unsigned)idx);
            uart_write_bytes(UART_NUM_0, outbuf, n);
            uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(500));
            continue;
        }

        float l_fp32[7] = {0}, l_int8[7] = {0};
        int64_t t0 = esp_timer_get_time();
        csi_net_forward_fp32(s_tensor, l_fp32);
        double fp32_ms = (esp_timer_get_time() - t0) / 1000.0;

        int64_t t1 = esp_timer_get_time();
        csi_net_forward_int8(s_tensor, l_int8);
        double int8_ms = (esp_timer_get_time() - t1) / 1000.0;

        int n = snprintf(
            outbuf, sizeof(outbuf),
            "{\"idx\":%u,\"fp32_ms\":%.2f,\"int8_ms\":%.2f,"
            "\"fp32\":[%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f],"
            "\"int8\":[%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f]}\n",
            (unsigned)idx, fp32_ms, int8_ms,
            l_fp32[0], l_fp32[1], l_fp32[2], l_fp32[3], l_fp32[4], l_fp32[5], l_fp32[6],
            l_int8[0], l_int8[1], l_int8[2], l_int8[3], l_int8[4], l_int8[5], l_int8[6]
        );
        uart_write_bytes(UART_NUM_0, outbuf, n);
        uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(500));
    }
}
