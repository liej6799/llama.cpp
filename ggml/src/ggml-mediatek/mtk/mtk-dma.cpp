#include "mtk-dma.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#define APUSYS_MAGICNO 'A'
#define MDW_MEM_IOCTL_ALLOC 0
#define MDW_MEM_IOCTL_MAP 2
#define MDW_MEM_IOCTL_UNMAP 3
#define MDW_MEM_TYPE_MAIN 0
#define MDW_CB_IN 1
#define MDW_CB_OUT 2

namespace {

struct mdw_mem_in {
    uint32_t op;
    uint64_t flags;
    union {
        struct {
            uint32_t type;
            uint32_t size;
            uint32_t align;
            uint64_t flags;
        } alloc;
        struct {
            uint64_t handle;
            uint32_t size;
        } map;
        struct {
            uint64_t handle;
        } unmap;
    };
};

struct mdw_mem_out {
    union {
        struct {
            uint64_t handle;
        } alloc;
        struct {
            uint32_t type;
            uint64_t device_va;
        } map;
    };
};

union mdw_mem_args {
    mdw_mem_in in;
    mdw_mem_out out;
};

struct mdw_subcmd_cmdbuf {
    uint64_t handle;
    uint32_t size;
    uint32_t align;
    uint32_t direction;
};

struct mdw_subcmd_info {
    uint32_t type;
    uint32_t suggest_time;
    uint32_t vlm_usage;
    uint32_t vlm_ctx_id;
    uint32_t vlm_force;
    uint32_t boost;
    uint32_t turbo_boost;
    uint32_t min_boost;
    uint32_t max_boost;
    uint32_t hse_en;
    uint32_t pack_id;
    uint32_t driver_time;
    uint32_t ip_time;
    uint32_t bw;
    uint32_t num_cmdbufs;
    uint64_t cmdbufs;
};

struct mdw_cmd_exec {
    uint64_t usr_id;
    uint64_t uid;
    uint32_t priority;
    uint32_t hardlimit;
    uint32_t softlimit;
    uint32_t power_save;
    uint32_t power_plcy;
    uint32_t power_dtime;
    uint32_t app_type;
    uint32_t flags;
    uint32_t num_subcmds;
    uint64_t subcmd_infos;
    uint64_t adj_matrix;
    uint64_t fence;
    uint64_t exec_infos;
};

struct mdw_cmd_in {
    uint32_t op;
    mdw_cmd_exec exec;
};

struct mdw_cmd_out {
    uint64_t id;
    uint64_t fence;
};

union mdw_cmd_args {
    mdw_cmd_in in;
    mdw_cmd_out out;
};

struct dma_buf_sync_local {
    uint64_t flags;
};

#define DMA_BUF_SYNC_READ (1ULL << 0)
#define DMA_BUF_SYNC_WRITE (2ULL << 0)
#define DMA_BUF_SYNC_START (0ULL << 2)
#define DMA_BUF_SYNC_END (1ULL << 2)
#define DMA_BUF_IOCTL_SYNC_LOCAL _IOW('b', 0, struct dma_buf_sync_local)

#define APU_MDW_IOCTL_MEM _IOWR(APUSYS_MAGICNO, 33, union mdw_mem_args)
#define APU_MDW_IOCTL_CMD _IOWR(APUSYS_MAGICNO, 34, union mdw_cmd_args)

static_assert(sizeof(mdw_mem_args) == 40, "memory ABI mismatch");
static_assert(sizeof(mdw_subcmd_cmdbuf) == 24, "buffer ABI mismatch");
static_assert(sizeof(mdw_subcmd_info) == 72, "subcommand ABI mismatch");
static_assert(sizeof(mdw_cmd_args) == 96, "command ABI mismatch");

bool report_error(const char * operation) {
    std::fprintf(stderr, "ggml-mediatek: %s: %s\n", operation, std::strerror(errno));
    return false;
}

} // namespace

struct mtk_dma_context {
    int fd;
    size_t buffer_count;
    bool release_requested;
};

struct mtk_dma_buffer {
    mtk_dma_context * ctx;
    int fd;
    uint32_t size;
    uint64_t device_address;
    uint8_t * data;
    bool device_mapped;
};

namespace {

void destroy_context(mtk_dma_context * ctx) {
    close(ctx->fd);
    delete ctx;
}

bool sync_buffer(const mtk_dma_buffer * buffer, uint64_t flags) {
    dma_buf_sync_local sync = {flags};
    return ioctl(buffer->fd, DMA_BUF_IOCTL_SYNC_LOCAL, &sync) >= 0 || report_error("DMA-BUF sync");
}

void unmap_device(mtk_dma_buffer * buffer) {
    if (!buffer->device_mapped) {
        return;
    }

    mdw_mem_args args = {};
    args.in.op = MDW_MEM_IOCTL_UNMAP;
    args.in.unmap.handle = static_cast<uint64_t>(buffer->fd);
    if (ioctl(buffer->ctx->fd, APU_MDW_IOCTL_MEM, &args) < 0) {
        report_error("APUSYS buffer unmap");
    }
}

} // namespace

mtk_dma_context * mtk_dma_init() {
    const int fd = open("/dev/apusys", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        report_error("open /dev/apusys");
        return nullptr;
    }

    auto * ctx = new (std::nothrow) mtk_dma_context{fd, 0, false};
    if (ctx == nullptr) {
        close(fd);
        errno = ENOMEM;
        report_error("context allocation");
    }
    return ctx;
}

void mtk_dma_free(mtk_dma_context * ctx) {
    if (ctx != nullptr) {
        ctx->release_requested = true;
        if (ctx->buffer_count == 0) {
            destroy_context(ctx);
        }
    }
}

mtk_dma_buffer * mtk_dma_buffer_alloc(
        mtk_dma_context * ctx, uint32_t size, uint32_t alignment, bool map_device) {
    if (ctx == nullptr || ctx->release_requested || size == 0) {
        errno = EINVAL;
        report_error("invalid APUSYS buffer allocation");
        return nullptr;
    }

    mdw_mem_args args = {};
    args.in.op = MDW_MEM_IOCTL_ALLOC;
    args.in.alloc.type = MDW_MEM_TYPE_MAIN;
    args.in.alloc.size = size;
    args.in.alloc.align = alignment;
    if (ioctl(ctx->fd, APU_MDW_IOCTL_MEM, &args) < 0) {
        report_error("APUSYS allocation");
        return nullptr;
    }

    auto * buffer = new (std::nothrow) mtk_dma_buffer {
        ctx,
        static_cast<int>(args.out.alloc.handle),
        size,
        0,
        nullptr,
        false,
    };
    if (buffer == nullptr) {
        close(static_cast<int>(args.out.alloc.handle));
        errno = ENOMEM;
        report_error("APUSYS buffer allocation");
        return nullptr;
    }

    buffer->data = static_cast<uint8_t *>(mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, buffer->fd, 0));
    if (buffer->data == MAP_FAILED) {
        report_error("APUSYS buffer mmap");
        close(buffer->fd);
        delete buffer;
        return nullptr;
    }

    if (map_device) {
        args = {};
        args.in.op = MDW_MEM_IOCTL_MAP;
        args.in.map.handle = static_cast<uint64_t>(buffer->fd);
        args.in.map.size = size;
        if (ioctl(ctx->fd, APU_MDW_IOCTL_MEM, &args) < 0) {
            report_error("APUSYS buffer map");
            munmap(buffer->data, buffer->size);
            close(buffer->fd);
            delete buffer;
            return nullptr;
        }
        buffer->device_address = args.out.map.device_va;
        buffer->device_mapped = true;
    }

    ++ctx->buffer_count;
    return buffer;
}

void mtk_dma_buffer_free(mtk_dma_buffer * buffer) {
    if (buffer == nullptr) {
        return;
    }

    mtk_dma_context * ctx = buffer->ctx;
    unmap_device(buffer);
    munmap(buffer->data, buffer->size);
    close(buffer->fd);
    delete buffer;
    --ctx->buffer_count;
    if (ctx->release_requested && ctx->buffer_count == 0) {
        destroy_context(ctx);
    }
}

bool mtk_dma_buffer_write(mtk_dma_buffer * buffer, const void * data, size_t size) {
    if (buffer == nullptr || size > buffer->size || (data == nullptr && size != 0)) {
        errno = EINVAL;
        return report_error("invalid DMA-BUF write");
    }
    void * mapped_data;
    if (!mtk_dma_buffer_begin_write(buffer, &mapped_data, nullptr)) {
        return false;
    }
    std::memset(mapped_data, 0, buffer->size);
    if (size != 0) {
        std::memcpy(mapped_data, data, size);
    }
    return mtk_dma_buffer_end_write(buffer);
}

bool mtk_dma_buffer_read(mtk_dma_buffer * buffer, void * data, size_t size) {
    if (buffer == nullptr || data == nullptr || size > buffer->size) {
        errno = EINVAL;
        return report_error("invalid DMA-BUF read");
    }
    if (!sync_buffer(buffer, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ)) {
        return false;
    }
    std::memcpy(data, buffer->data, size);
    return sync_buffer(buffer, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
}

uint64_t mtk_dma_buffer_device_address(const mtk_dma_buffer * buffer) {
    return buffer != nullptr ? buffer->device_address : 0;
}

bool mtk_dma_buffer_begin_write(mtk_dma_buffer * buffer, void ** data, size_t * size) {
    if (buffer == nullptr || data == nullptr) {
        errno = EINVAL;
        return report_error("invalid DMA-BUF mapped write");
    }
    if (!sync_buffer(buffer, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE)) {
        return false;
    }
    *data = buffer->data;
    if (size != nullptr) {
        *size = buffer->size;
    }
    return true;
}

bool mtk_dma_buffer_end_write(mtk_dma_buffer * buffer) {
    if (buffer == nullptr) {
        errno = EINVAL;
        return report_error("invalid DMA-BUF mapped write completion");
    }
    return sync_buffer(buffer, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}

size_t mtk_dma_buffer_size(const mtk_dma_buffer * buffer) {
    return buffer != nullptr ? buffer->size : 0;
}

bool mtk_dma_submit_timeout(
        mtk_dma_context * ctx,
        const mtk_dma_command_buffer * command_buffers,
        size_t n_command_buffers,
        const mtk_dma_buffer * exec_info,
        int timeout_ms) {
    const mtk_dma_subcommand subcommand = {command_buffers, n_command_buffers};
    const uint8_t adjacency = 0;
    return mtk_dma_submit_subcommands_timeout(ctx, &subcommand, 1, &adjacency, exec_info, timeout_ms);
}

bool mtk_dma_submit_subcommands_timeout(
        mtk_dma_context * ctx,
        const mtk_dma_subcommand * subcommands,
        size_t n_subcommands,
        const uint8_t * adjacency,
        const mtk_dma_buffer * exec_info,
        int timeout_ms) {
    if (ctx == nullptr || subcommands == nullptr || n_subcommands == 0 || n_subcommands > 64 ||
        adjacency == nullptr || exec_info == nullptr || exec_info->ctx != ctx ||
        exec_info->size < n_subcommands * 48) {
        errno = EINVAL;
        return report_error("invalid APUSYS submission");
    }

    std::vector<mdw_subcmd_cmdbuf> descriptors(n_subcommands * 16);
    std::vector<mdw_subcmd_info> infos(n_subcommands);
    for (size_t subcommand_index = 0; subcommand_index < n_subcommands; ++subcommand_index) {
        const mtk_dma_subcommand & source_subcommand = subcommands[subcommand_index];
        if (source_subcommand.command_buffers == nullptr || source_subcommand.n_command_buffers == 0 ||
            source_subcommand.n_command_buffers > 16) {
            errno = EINVAL;
            return report_error("invalid APUSYS command buffer");
        }
        mdw_subcmd_cmdbuf * destination = descriptors.data() + subcommand_index * 16;
        for (size_t i = 0; i < source_subcommand.n_command_buffers; ++i) {
            const mtk_dma_command_buffer & src = source_subcommand.command_buffers[i];
            if (src.buffer == nullptr || src.buffer->ctx != ctx || src.size > src.buffer->size ||
                (src.direction != MTK_DMA_INPUT && src.direction != MTK_DMA_OUTPUT)) {
                errno = EINVAL;
                return report_error("invalid APUSYS command buffer");
            }
            destination[i] = {
                static_cast<uint64_t>(src.buffer->fd),
                src.size,
                src.alignment,
                static_cast<uint32_t>(src.direction == MTK_DMA_INPUT ? MDW_CB_IN : MDW_CB_OUT),
            };
        }

        mdw_subcmd_info & info = infos[subcommand_index];
        info.type = 2;
        info.vlm_usage = 0x00200000;
        info.vlm_ctx_id = 2;
        info.boost = 100;
        info.turbo_boost = 1;
        info.min_boost = 100;
        info.max_boost = 100;
        info.num_cmdbufs = static_cast<uint32_t>(source_subcommand.n_command_buffers);
        info.cmdbufs = reinterpret_cast<uint64_t>(destination);
    }

    mdw_cmd_args command = {};
    command.in.exec.uid = reinterpret_cast<uint64_t>(&command);
    command.in.exec.priority = 10;
    command.in.exec.power_plcy = 2;
    command.in.exec.power_dtime = 2000;
    command.in.exec.num_subcmds = static_cast<uint32_t>(n_subcommands);
    command.in.exec.subcmd_infos = reinterpret_cast<uint64_t>(infos.data());
    command.in.exec.adj_matrix = reinterpret_cast<uint64_t>(adjacency);
    command.in.exec.exec_infos = static_cast<uint64_t>(exec_info->fd);
    if (ioctl(ctx->fd, APU_MDW_IOCTL_CMD, &command) < 0) {
        return report_error("APUSYS command submit");
    }

    const int fence = static_cast<int>(command.out.fence);
    pollfd wait_fence = {fence, POLLIN, 0};
    int poll_result;
    do {
        poll_result = poll(&wait_fence, 1, timeout_ms);
    } while (poll_result < 0 && errno == EINTR);

    bool timed_out = poll_result == 0;
    if (timed_out) {
        errno = ETIMEDOUT;
        report_error("APUSYS command fence");
        do {
            poll_result = poll(&wait_fence, 1, -1);
        } while (poll_result < 0 && errno == EINTR);
    }
    if (poll_result < 0) {
        close(fence);
        return report_error("APUSYS command fence");
    }
    if ((wait_fence.revents & POLLIN) == 0) {
        errno = EIO;
        close(fence);
        return report_error("APUSYS command fence status");
    }

    close(fence);
    return !timed_out;
}

bool mtk_dma_submit(
        mtk_dma_context * ctx,
        const mtk_dma_command_buffer * command_buffers,
        size_t n_command_buffers,
        const mtk_dma_buffer * exec_info) {
    return mtk_dma_submit_timeout(ctx, command_buffers, n_command_buffers, exec_info, -1);
}
