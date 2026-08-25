if (NOT GGML_CPU)
    message(FATAL_ERROR "The MediaTek backend requires GGML_CPU for unsupported operations")
endif()

ggml_add_backend_library(ggml-mediatek
                         ggml-mediatek.cpp
                         ../../include/ggml-mediatek.h)

target_compile_definitions(ggml-mediatek PRIVATE GGML_USE_MEDIATEK)
target_link_libraries(ggml-mediatek PRIVATE ggml-cpu)
