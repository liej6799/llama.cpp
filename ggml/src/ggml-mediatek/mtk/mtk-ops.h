#pragma once

#include "mtk-dma.h"

#include "ggml.h"

#include <cstddef>
#include <cstdint>

enum mtk_op {
    MTK_OP_MUL,
    MTK_OP_ADD,
    MTK_OP_SUB,
};

struct mtk_mul_mat_workspace;

struct mtk_binary_context {
    mtk_dma_context * dma;
    mtk_op op;
    const uint16_t * src0;
    const uint16_t * src1;
    uint16_t * dst;
    uint32_t elements;
};

struct mtk_mul_mat_context {
    mtk_dma_context * dma;
    mtk_mul_mat_workspace * workspace;
    const void * weights;
    bool cache_weights;
    const void * input;
    bool input_f32;
    float * output;
    uint32_t m;
    uint32_t k;
    uint32_t n;
};

struct mtk_soft_max_context {
    mtk_dma_context * dma;
    const float * src;
    float * dst;
    uint64_t rows;
    uint32_t width;
    float scale;
};

bool op_binary(const mtk_binary_context * op_context);
mtk_mul_mat_workspace * mtk_mul_mat_workspace_create(mtk_dma_context * dma);
void mtk_mul_mat_workspace_free(mtk_mul_mat_workspace * workspace);
bool op_mul_mat(const mtk_mul_mat_context * op_context);
bool op_mul_mat_batch(const mtk_mul_mat_context * op_contexts, size_t count);
bool op_soft_max(const mtk_soft_max_context * op_context);
