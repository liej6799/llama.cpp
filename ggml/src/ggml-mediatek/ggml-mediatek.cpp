#include "ggml-mediatek.h"
#include "mtk/mtk-ops.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

struct ggml_backend_mediatek_context {
    mtk_dma_context * dma;
    mtk_mul_mat_workspace * mul_mat_workspace;
};

static ggml_guid_t ggml_backend_mediatek_guid(void) {
    static ggml_guid guid = {
        0x93, 0x11, 0x2c, 0x6a, 0x87, 0xf4, 0x43, 0x36,
        0x98, 0x14, 0x4d, 0x65, 0x64, 0x69, 0x61, 0x54,
    };
    return &guid;
}

static const char * ggml_backend_mediatek_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "MediaTek";
}

static void ggml_backend_mediatek_free(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_backend_mediatek_context *>(backend->context);
    mtk_mul_mat_workspace_free(ctx->mul_mat_workspace);
    mtk_dma_free(ctx->dma);
    delete ctx;
    delete backend;
}

static inline bool is_compute_op(const ggml_tensor * node) {
    return !(ggml_op_is_empty(node->op) || ggml_is_empty(node));
}

static bool ggml_mediatek_binary(ggml_backend_mediatek_context * ctx, const struct ggml_tensor * node) {
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    mtk_op op;
    switch (node->op) {
        case GGML_OP_MUL: op = MTK_OP_MUL; break;
        case GGML_OP_ADD: op = MTK_OP_ADD; break;
        case GGML_OP_SUB: op = MTK_OP_SUB; break;
        default: return false;
    }

    const mtk_binary_context op_context = {
        /* .dma      = */ ctx->dma,
        /* .op       = */ op,
        /* .src0     = */ static_cast<const uint16_t *>(src0->data),
        /* .src1     = */ static_cast<const uint16_t *>(src1->data),
        /* .dst      = */ static_cast<uint16_t *>(node->data),
        /* .elements = */ static_cast<uint32_t>(ggml_nelements(node)),
    };
    return op_binary(&op_context);
}

static mtk_mul_mat_context ggml_mediatek_mul_mat_context(
        ggml_backend_mediatek_context * ctx, const struct ggml_tensor * node) {
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    return {
        /* .dma           = */ ctx->dma,
        /* .workspace     = */ ctx->mul_mat_workspace,
        /* .weights       = */ src0->data,
        /* .cache_weights = */ src0->buffer != nullptr &&
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
        /* .input         = */ src1->data,
        /* .input_f32     = */ src1->type == GGML_TYPE_F32,
        /* .output        = */ static_cast<float *>(node->data),
        /* .m             = */ static_cast<uint32_t>(src1->ne[1]),
        /* .k             = */ static_cast<uint32_t>(src0->ne[0]),
        /* .n             = */ static_cast<uint32_t>(src0->ne[1]),
    };
}

static bool ggml_mediatek_mul_mat(ggml_backend_mediatek_context * ctx, const struct ggml_tensor * node) {
    const mtk_mul_mat_context op_context = ggml_mediatek_mul_mat_context(ctx, node);
    return op_mul_mat(&op_context);
}

static bool ranges_overlap(const void * first, size_t first_size, const void * second, size_t second_size) {
    const uintptr_t first_begin = reinterpret_cast<uintptr_t>(first);
    const uintptr_t second_begin = reinterpret_cast<uintptr_t>(second);
    if (first_size == 0 || second_size == 0) {
        return false;
    }
    return first_begin < second_begin ? second_begin - first_begin < first_size :
                                        first_begin - second_begin < second_size;
}

static bool ggml_mediatek_mul_mat_has_safe_aliasing(const ggml_tensor * node) {
    const ggml_tensor * weights = node->src[0];
    const ggml_tensor * input = node->src[1];
    return node->data != nullptr && weights != nullptr && weights->data != nullptr &&
        input != nullptr && input->data != nullptr &&
        !ranges_overlap(node->data, ggml_nbytes(node), weights->data, ggml_nbytes(weights)) &&
        !ranges_overlap(node->data, ggml_nbytes(node), input->data, ggml_nbytes(input));
}

static bool ggml_mediatek_can_batch_mul_mat(const ggml_tensor * first, const ggml_tensor * second) {
    if (first == nullptr || second == nullptr || first->op != GGML_OP_MUL_MAT || second->op != GGML_OP_MUL_MAT ||
        first->src[0] == nullptr || first->src[1] == nullptr || second->src[0] == nullptr ||
        second->src[1] == nullptr || first->src[1] != second->src[1] ||
        first->src[0]->ne[0] != second->src[0]->ne[0] || first->src[1]->ne[1] != second->src[1]->ne[1] ||
        first->src[1]->type != second->src[1]->type || first->data == nullptr || second->data == nullptr ||
        first->view_src != nullptr || second->view_src != nullptr ||
        static_cast<uint64_t>(first->ne[0]) + second->ne[0] > 11008) {
        return false;
    }
    return ggml_mediatek_mul_mat_has_safe_aliasing(first) &&
        ggml_mediatek_mul_mat_has_safe_aliasing(second) &&
        !ranges_overlap(first->data, ggml_nbytes(first), second->data, ggml_nbytes(second));
}

static bool ggml_mediatek_mul_mat_batch(
        ggml_backend_mediatek_context * ctx, ggml_tensor * const * nodes, size_t count) {
    mtk_mul_mat_context op_contexts[3];
    for (size_t i = 0; i < count; ++i) {
        op_contexts[i] = ggml_mediatek_mul_mat_context(ctx, nodes[i]);
    }
    return op_mul_mat_batch(op_contexts, count);
}

static bool ggml_mediatek_soft_max(ggml_backend_mediatek_context * ctx, const struct ggml_tensor * node) {
    float scale;
    std::memcpy(&scale, node->op_params, sizeof(scale));
    const mtk_soft_max_context op_context = {
        /* .dma   = */ ctx->dma,
        /* .src   = */ static_cast<const float *>(node->src[0]->data),
        /* .dst   = */ static_cast<float *>(node->data),
        /* .rows  = */ static_cast<uint64_t>(ggml_nrows(node)),
        /* .width = */ static_cast<uint32_t>(node->ne[0]),
        /* .scale = */ scale,
    };
    return op_soft_max(&op_context);
}

static enum ggml_status ggml_backend_mediatek_graph_compute(ggml_backend_t backend, struct ggml_cgraph * graph) {
    auto * ctx = static_cast<ggml_backend_mediatek_context *>(backend->context);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];

        if (!is_compute_op(node)) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_SUB:
                if (!ggml_mediatek_binary(ctx, node)) {
                    return GGML_STATUS_FAILED;
                }
                break;
            case GGML_OP_MUL_MAT:
                {
                    if (!ggml_mediatek_mul_mat_has_safe_aliasing(node)) {
                        return GGML_STATUS_FAILED;
                    }
                    ggml_tensor * batch[3] = {node};
                    size_t batch_count = 1;
                    uint64_t total_n = node->ne[0];
                    while (batch_count < sizeof(batch) / sizeof(batch[0]) &&
                           i + static_cast<int>(batch_count) < graph->n_nodes) {
                        ggml_tensor * candidate = graph->nodes[i + batch_count];
                        bool can_batch = total_n + candidate->ne[0] <= 11008;
                        for (size_t j = 0; can_batch && j < batch_count; ++j) {
                            can_batch = ggml_mediatek_can_batch_mul_mat(batch[j], candidate);
                        }
                        if (!can_batch) {
                            break;
                        }
                        batch[batch_count++] = candidate;
                        total_n += candidate->ne[0];
                    }
                    if (batch_count > 1) {
                        if (!ggml_mediatek_mul_mat_batch(ctx, batch, batch_count)) {
                            return GGML_STATUS_FAILED;
                        }
                        i += static_cast<int>(batch_count) - 1;
                    } else if (!ggml_mediatek_mul_mat(ctx, node)) {
                        return GGML_STATUS_FAILED;
                    }
                }
                break;
            case GGML_OP_SOFT_MAX:
                if (!ggml_mediatek_soft_max(ctx, node)) {
                    return GGML_STATUS_FAILED;
                }
                break;
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;
            default:
                GGML_LOG_ERROR("ggml-mediatek: graph-compute %s is not supported\n", ggml_op_desc(node));
                return GGML_STATUS_FAILED;
        }
    }

    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i ggml_backend_mediatek_i = {
    /* .get_name           = */ ggml_backend_mediatek_get_name,
    /* .free               = */ ggml_backend_mediatek_free,
    /* .set_tensor_async   = */ nullptr,
    /* .get_tensor_async   = */ nullptr,
    /* .cpy_tensor_async   = */ nullptr,
    /* .synchronize        = */ nullptr,
    /* .graph_plan_create  = */ nullptr,
    /* .graph_plan_free    = */ nullptr,
    /* .graph_plan_update  = */ nullptr,
    /* .graph_plan_compute = */ nullptr,
    /* .graph_compute      = */ ggml_backend_mediatek_graph_compute,
    /* .event_record       = */ nullptr,
    /* .event_wait         = */ nullptr,
    /* .graph_optimize     = */ nullptr,
};

static const char * ggml_backend_mediatek_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "MediaTek";
}

static const char * ggml_backend_mediatek_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "MediaTek APUSYS accelerator";
}

static void ggml_backend_mediatek_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    // ~2GB per session for now
    *free  = 2ULL * 1024 * 1024 * 1024;
    *total = *free;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_mediatek_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_mediatek_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_mediatek_device_get_name(dev);
    props->description = ggml_backend_mediatek_device_get_description(dev);
    props->type        = ggml_backend_mediatek_device_get_type(dev);
    props->device_id   = nullptr;
    ggml_backend_mediatek_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                = */ false,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ false,
        /* .events               = */ false,
    };
}

static ggml_backend_t ggml_backend_mediatek_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);

    mtk_dma_context * dma = mtk_dma_init();
    if (dma == nullptr) {
        return nullptr;
    }
    mtk_mul_mat_workspace * mul_mat_workspace = mtk_mul_mat_workspace_create(dma);
    if (mul_mat_workspace == nullptr) {
        mtk_dma_free(dma);
        return nullptr;
    }

    auto * ctx = new ggml_backend_mediatek_context {
        /* .dma               = */ dma,
        /* .mul_mat_workspace = */ mul_mat_workspace,
    };

    return new ggml_backend {
        /* .guid    = */ ggml_backend_mediatek_guid(),
        /* .iface   = */ ggml_backend_mediatek_i,
        /* .device  = */ dev,
        /* .context = */ ctx,
    };
}

static ggml_backend_buffer_type_t ggml_backend_mediatek_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cpu_buffer_type();
}

static bool ggml_backend_mediatek_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL:
        case GGML_OP_ADD:
        case GGML_OP_SUB: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            return src0 != nullptr && src1 != nullptr &&
                   op->type == GGML_TYPE_F16 && src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 &&
                   ggml_are_same_shape(op, src0) && ggml_are_same_shape(op, src1) &&
                   ggml_is_contiguous(op) && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                   ggml_nelements(op) > 0 && ggml_nelements(op) <= 1024;
        }

        case GGML_OP_MUL_MAT: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            return src0 != nullptr && src1 != nullptr &&
                   op->type == GGML_TYPE_F32 &&
                   src0->type == GGML_TYPE_F16 &&
                   (src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32) &&
                   ggml_is_matrix(src0) && ggml_is_matrix(src1) && ggml_is_matrix(op) &&
                    ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op) &&
                    src0->ne[0] == src1->ne[0] && op->ne[0] == src0->ne[1] && op->ne[1] == src1->ne[1] &&
                    src0->ne[0] >= 16 && src0->ne[0] <= 4096 && src0->ne[0] % 16 == 0 &&
                    src0->ne[1] >= 16 && src0->ne[1] <= 11008 && src0->ne[1] % 16 == 0 &&
                    src1->ne[1] > 0 &&
                     static_cast<uint64_t>(src1->ne[1]) <= std::numeric_limits<uint32_t>::max();
        }

        case GGML_OP_SOFT_MAX: {
            const ggml_tensor * src0 = op->src[0];
            float scale;
            float max_bias;
            std::memcpy(&scale, op->op_params, sizeof(scale));
            std::memcpy(
                    &max_bias,
                    reinterpret_cast<const uint8_t *>(op->op_params) + sizeof(scale),
                    sizeof(max_bias));
            return src0 != nullptr && op->src[1] == nullptr && op->src[2] == nullptr &&
                   op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(op, src0) && ggml_is_contiguous(op) && ggml_is_contiguous(src0) &&
                   op->ne[0] > 0 && op->ne[0] <= 16 &&
                   ggml_nrows(op) > 0 && std::isfinite(scale) && max_bias == 0.0f;
        }

        default:
            return false;
    }
}

static bool ggml_backend_mediatek_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static const struct ggml_backend_device_i ggml_backend_mediatek_device_i = {
    /* .get_name             = */ ggml_backend_mediatek_device_get_name,
    /* .get_description      = */ ggml_backend_mediatek_device_get_description,
    /* .get_memory           = */ ggml_backend_mediatek_device_get_memory,
    /* .get_type             = */ ggml_backend_mediatek_device_get_type,
    /* .get_props            = */ ggml_backend_mediatek_device_get_props,
    /* .init_backend         = */ ggml_backend_mediatek_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_mediatek_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_mediatek_device_supports_op,
    /* .supports_buft        = */ ggml_backend_mediatek_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * ggml_backend_mediatek_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "MediaTek";
}

static size_t ggml_backend_mediatek_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t ggml_backend_mediatek_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device device = {
        /* .iface   = */ ggml_backend_mediatek_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &device;
}

static const struct ggml_backend_reg_i ggml_backend_mediatek_reg_i = {
    /* .get_name         = */ ggml_backend_mediatek_reg_get_name,
    /* .get_device_count = */ ggml_backend_mediatek_reg_get_device_count,
    /* .get_device       = */ ggml_backend_mediatek_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

ggml_backend_reg_t ggml_backend_mediatek_reg(void) {
    static struct ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_mediatek_reg_i,
        /* .context     = */ nullptr,
    };

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_mediatek_reg)
