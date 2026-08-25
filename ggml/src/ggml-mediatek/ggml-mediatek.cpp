#include "ggml-mediatek.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

struct ggml_backend_mediatek_context {
    ggml_backend_t cpu_backend;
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
    ggml_backend_free(ctx->cpu_backend);
    delete ctx;
    delete backend;
}

static enum ggml_status ggml_backend_mediatek_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = static_cast<ggml_backend_mediatek_context *>(backend->context);

    // Reference path until the MediaTek kernels replace each supported operation.
    return ggml_backend_graph_compute(ctx->cpu_backend, cgraph);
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
    return "MediaTek accelerator (CPU fallback)";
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

    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    if (cpu_backend == nullptr) {
        return nullptr;
    }

    auto * ctx = new ggml_backend_mediatek_context {
        /* .cpu_backend = */ cpu_backend,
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
    GGML_UNUSED(op);

    bool supp = false;

    switch (op->op) {
      case GGML_OP_MUL:
      case GGML_OP_ADD:
      case GGML_OP_SUB:
        supp = true;
        break;

        default:
            break;
    }

    // Operations not listed above return false and follow the scheduler's CPU fallback path.
    return supp;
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
