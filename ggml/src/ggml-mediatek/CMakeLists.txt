if (NOT GGML_CPU)
    message(FATAL_ERROR "The MediaTek backend requires GGML_CPU for unsupported operations")
endif()

ggml_add_backend_library(ggml-mediatek
                         ggml-mediatek.cpp
                          mtk/binary-ops.cpp
                          mtk/mul-mat.cpp
                          mtk/soft-max.cpp
                          mtk/soft-max-command.inc
                          mtk/mtk-dma.cpp
                         mtk/mtk-dma.h
                         mtk/mtk-ops.h
                         ../../include/ggml-mediatek.h)

target_compile_definitions(ggml-mediatek PRIVATE GGML_USE_MEDIATEK)
