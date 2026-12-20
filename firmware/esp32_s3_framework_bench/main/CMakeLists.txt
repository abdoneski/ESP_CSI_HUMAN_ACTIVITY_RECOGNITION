idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp_timer esp_psram heap espressif__esp-dl espressif__esp-tflite-micro
)
