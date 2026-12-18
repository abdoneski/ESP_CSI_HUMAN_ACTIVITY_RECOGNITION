idf_component_register(
    SRCS "main.c" "csi_net_infer.c" "csi_opt_kernels.c"
    INCLUDE_DIRS "."
)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -funroll-loops)
