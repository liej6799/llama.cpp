#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define APUSYS_MAGICNO 'A'
#define MDW_MEM_IOCTL_ALLOC 0
#define MDW_MEM_IOCTL_MAP 2
#define MDW_MEM_TYPE_MAIN 0
#define MDW_CB_IN 1
#define MDW_CB_OUT 2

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
    };
};

struct mdw_mem_out {
    union {
        struct { uint64_t handle; } alloc;
        struct {
            uint32_t type;
            uint64_t device_va;
        } map;
    };
};

union mdw_mem_args {
    struct mdw_mem_in in;
    struct mdw_mem_out out;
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
    struct mdw_cmd_exec exec;
};

struct mdw_cmd_out {
    uint64_t id;
    uint64_t fence;
};

union mdw_cmd_args {
    struct mdw_cmd_in in;
    struct mdw_cmd_out out;
};

struct dma_buf_sync_local { uint64_t flags; };
#define DMA_BUF_SYNC_READ (1ULL << 0)
#define DMA_BUF_SYNC_WRITE (2ULL << 0)
#define DMA_BUF_SYNC_START (0ULL << 2)
#define DMA_BUF_SYNC_END (1ULL << 2)
#define DMA_BUF_IOCTL_SYNC_LOCAL _IOW('b', 0, struct dma_buf_sync_local)

#define APU_MDW_IOCTL_MEM _IOWR(APUSYS_MAGICNO, 33, union mdw_mem_args)
#define APU_MDW_IOCTL_CMD _IOWR(APUSYS_MAGICNO, 34, union mdw_cmd_args)

struct apu_buffer {
    int fd;
    uint32_t size;
    uint64_t dva;
    unsigned char *data;
};

static void fail(const char *operation) {
    fprintf(stderr, "%s: %s\n", operation, strerror(errno));
    exit(1);
}

static void sync_buffer(int fd, uint64_t flags) {
    struct dma_buf_sync_local sync = {.flags = flags};
    if (ioctl(fd, DMA_BUF_IOCTL_SYNC_LOCAL, &sync) < 0) fail("DMA-BUF sync");
}

static struct apu_buffer allocate_buffer(int apusys, uint32_t size, uint32_t align,
                                         bool map_device) {
    union mdw_mem_args args;
    memset(&args, 0, sizeof(args));
    args.in.op = MDW_MEM_IOCTL_ALLOC;
    args.in.alloc.type = MDW_MEM_TYPE_MAIN;
    args.in.alloc.size = size;
    args.in.alloc.align = align;
    if (ioctl(apusys, APU_MDW_IOCTL_MEM, &args) < 0) fail("APUSYS allocation");

    struct apu_buffer buffer = {.fd = (int)args.out.alloc.handle, .size = size};
    buffer.data = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, buffer.fd, 0);
    if (buffer.data == MAP_FAILED) fail("APUSYS buffer mmap");
    if (map_device) {
        memset(&args, 0, sizeof(args));
        args.in.op = MDW_MEM_IOCTL_MAP;
        args.in.map.handle = (uint64_t)buffer.fd;
        args.in.map.size = size;
        if (ioctl(apusys, APU_MDW_IOCTL_MEM, &args) < 0) fail("APUSYS buffer map");
        buffer.dva = args.out.map.device_va;
    }
    return buffer;
}

static void load_file(struct apu_buffer *buffer, const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail(path);
    sync_buffer(buffer->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    size_t done = 0;
    while (done < buffer->size) {
        ssize_t count = read(fd, buffer->data + done, buffer->size - done);
        if (count < 0) fail("read capture file");
        if (count == 0) break;
        done += (size_t)count;
    }
    close(fd);
    if (done != buffer->size) {
        fprintf(stderr, "%s has %zu bytes; expected %u\n", path, done, buffer->size);
        exit(1);
    }
    sync_buffer(buffer->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}

static void zero_buffer(struct apu_buffer *buffer) {
    sync_buffer(buffer->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(buffer->data, 0, buffer->size);
    sync_buffer(buffer->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}

static uint32_t get_u32(const unsigned char *data, size_t offset) {
    uint32_t value;
    memcpy(&value, data + offset, sizeof(value));
    return value;
}

static unsigned replace_u32(unsigned char *data, size_t size, uint32_t old_value,
                            uint32_t new_value) {
    unsigned replacements = 0;
    for (size_t offset = 0; offset + sizeof(uint32_t) <= size; offset += sizeof(uint32_t)) {
        if (get_u32(data, offset) == old_value) {
            memcpy(data + offset, &new_value, sizeof(new_value));
            ++replacements;
        }
    }
    return replacements;
}

int main(void) {
    _Static_assert(sizeof(union mdw_mem_args) == 40, "memory ABI mismatch");
    _Static_assert(sizeof(struct mdw_subcmd_cmdbuf) == 24, "buffer ABI mismatch");
    _Static_assert(sizeof(struct mdw_subcmd_info) == 72, "subcommand ABI mismatch");
    _Static_assert(sizeof(union mdw_cmd_args) == 96, "command ABI mismatch");

    int apusys = open("/dev/apusys", O_RDWR | O_CLOEXEC);
    if (apusys < 0) fail("open /dev/apusys");

    struct apu_buffer weights = allocate_buffer(apusys, 4096, 4096, true);
    struct apu_buffer intermediate = allocate_buffer(apusys, 4096, 4096, true);
    struct apu_buffer input = allocate_buffer(apusys, 4096, 4096, true);
    struct apu_buffer output = allocate_buffer(apusys, 4096, 4096, true);
    load_file(&weights, "/tmp/apusys-capture-sc100-cb0-h11.bin");
    zero_buffer(&intermediate);
    load_file(&input, "/tmp/apusys-capture-sc100-cb8-h25.bin");
    zero_buffer(&output);

    struct apu_buffer edma_command = allocate_buffer(apusys, 21, 256, false);
    struct apu_buffer edma_info = allocate_buffer(apusys, 64, 256, false);
    struct apu_buffer mdla_info = allocate_buffer(apusys, 32, 256, false);
    struct apu_buffer mdla_output = allocate_buffer(apusys, 16, 256, false);
    struct apu_buffer mdla_command = allocate_buffer(apusys, 336, 256, false);
    struct apu_buffer exec_info = allocate_buffer(apusys, 96, 256, false);
    load_file(&edma_command, "/tmp/apusys-capture-sc0-cb0-h21.bin");
    load_file(&edma_info, "/tmp/apusys-capture-sc0-cb1-h13.bin");
    load_file(&mdla_info, "/tmp/apusys-capture-sc1-cb0-h22.bin");
    zero_buffer(&mdla_output);
    load_file(&mdla_command, "/tmp/apusys-capture-sc1-cb2-h12.bin");
    zero_buffer(&exec_info);

    uint32_t old_input = get_u32(edma_info.data, 0x1c);
    uint32_t old_intermediate = get_u32(edma_info.data, 0x20);
    uint32_t old_weights_packed = get_u32(mdla_command.data, 0x48);
    uint32_t old_intermediate_packed = get_u32(mdla_command.data, 0x98);
    uint32_t old_output_packed = get_u32(mdla_command.data, 0x114);

    sync_buffer(edma_info.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    unsigned edma_input_relocs = replace_u32(edma_info.data, edma_info.size, old_input,
                                              (uint32_t)input.dva);
    unsigned edma_temp_relocs = replace_u32(edma_info.data, edma_info.size, old_intermediate,
                                             (uint32_t)intermediate.dva);
    sync_buffer(edma_info.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    sync_buffer(mdla_command.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    unsigned weight_relocs = replace_u32(mdla_command.data, mdla_command.size,
                                          old_weights_packed, (uint32_t)(weights.dva >> 4));
    weight_relocs += replace_u32(mdla_command.data, mdla_command.size,
                                  old_weights_packed + 0x10,
                                  (uint32_t)((weights.dva + 0x100) >> 4));
    unsigned temp_relocs = replace_u32(mdla_command.data, mdla_command.size,
                                        old_intermediate_packed,
                                        (uint32_t)(intermediate.dva >> 4));
    unsigned output_relocs = replace_u32(mdla_command.data, mdla_command.size,
                                          old_output_packed, (uint32_t)(output.dva >> 4));
    sync_buffer(mdla_command.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    printf("DVA weights=0x%" PRIx64 " temp=0x%" PRIx64 " input=0x%" PRIx64
           " output=0x%" PRIx64 "\n", weights.dva, intermediate.dva, input.dva, output.dva);
    printf("relocations EDMA=%u/%u MDLA=%u/%u/%u\n", edma_input_relocs,
           edma_temp_relocs, weight_relocs, temp_relocs, output_relocs);
    if (edma_input_relocs != 1 || edma_temp_relocs != 1 || weight_relocs != 2 ||
        temp_relocs != 1 || output_relocs != 1) {
        fprintf(stderr, "captured command relocation count mismatch; refusing submission\n");
        return 2;
    }

    struct mdw_subcmd_cmdbuf edma_buffers[] = {
        {(uint64_t)edma_command.fd, 21, 256, MDW_CB_IN},
        {(uint64_t)edma_info.fd, 64, 256, MDW_CB_IN},
    };
    struct mdw_subcmd_cmdbuf mdla_buffers[] = {
        {(uint64_t)mdla_info.fd, 32, 256, MDW_CB_IN},
        {(uint64_t)mdla_output.fd, 16, 256, MDW_CB_OUT},
        {(uint64_t)mdla_command.fd, 336, 256, MDW_CB_IN},
    };
    struct mdw_subcmd_info subcommands[2];
    int metadata = open("/tmp/apusys-capture-subcommands.bin", O_RDONLY | O_CLOEXEC);
    if (metadata < 0 || read(metadata, subcommands, sizeof(subcommands)) != sizeof(subcommands)) {
        fail("load captured subcommands");
    }
    close(metadata);
    subcommands[0].cmdbufs = (uint64_t)(uintptr_t)edma_buffers;
    subcommands[1].cmdbufs = (uint64_t)(uintptr_t)mdla_buffers;
    const uint8_t adjacency[] = {0, 1, 0, 0};

    union mdw_cmd_args command;
    metadata = open("/tmp/apusys-capture-command.bin", O_RDONLY | O_CLOEXEC);
    if (metadata < 0 || read(metadata, &command, sizeof(command)) != sizeof(command)) {
        fail("load captured command");
    }
    close(metadata);
    command.in.exec.uid = (uint64_t)(uintptr_t)&command;
    command.in.exec.subcmd_infos = (uint64_t)(uintptr_t)subcommands;
    command.in.exec.adj_matrix = (uint64_t)(uintptr_t)adjacency;
    command.in.exec.fence = 0;
    command.in.exec.exec_infos = (uint64_t)exec_info.fd;

    if (ioctl(apusys, APU_MDW_IOCTL_CMD, &command) < 0) fail("APUSYS command submit");
    int fence = (int)command.out.fence;
    struct pollfd wait_fence = {.fd = fence, .events = POLLIN};
    int poll_result = poll(&wait_fence, 1, 5000);
    if (poll_result <= 0) {
        if (poll_result == 0) errno = ETIMEDOUT;
        fail("APUSYS command fence");
    }
    close(fence);

    sync_buffer(output.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    printf("direct MDLA output: [%u, %u], expected [132, 133]\n",
           output.data[0], output.data[1]);
    int valid = output.data[0] == 132 && output.data[1] == 133;
    sync_buffer(output.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    close(apusys);
    return valid ? 0 : 3;
}
