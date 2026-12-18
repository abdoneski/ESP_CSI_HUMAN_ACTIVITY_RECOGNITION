idf_component_register(
    SRCS "main.c" "csi_net_infer.c"
    INCLUDE_DIRS "."
    REQUIRES esp_timer freertos esp_psram esp_driver_uart
)
