idf_component_register(
    SRCS "main.c" "csi_net_infer.c" "csi_opt_kernels.c"
    INCLUDE_DIRS "."
    REQUIRES esp_driver_tsens esp_timer heap esp_hw_support freertos
)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -funroll-loops)
