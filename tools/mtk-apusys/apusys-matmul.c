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
    uint8_t *data;
};

struct options {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    const char *a_path;
    const char *b_path;
    const char *c_path;
    const char *template_dir;
};

static void fail(const char *operation) {
    fprintf(stderr, "%s: %s\n", operation, strerror(errno));
    exit(1);
}

static void usage(const char *program) {
    fprintf(stderr,
            "Usage: %s --m M --k K --n N --a A.u8 --b B.u8 --c C.u8 "
            "[--template DIR]\n", program);
    exit(2);
}

static uint32_t parse_dimension(const char *text, const char *name) {
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value == 0 || value > UINT32_MAX) {
        fprintf(stderr, "invalid %s dimension: %s\n", name, text);
        exit(2);
    }
    return (uint32_t)value;
}

static struct options parse_options(int argc, char **argv) {
    struct options options = {0};
    for (int i = 1; i < argc; ++i) {
        if (i + 1 >= argc) usage(argv[0]);
        const char *value = argv[++i];
        if (strcmp(argv[i - 1], "--m") == 0) options.m = parse_dimension(value, "M");
        else if (strcmp(argv[i - 1], "--k") == 0) options.k = parse_dimension(value, "K");
        else if (strcmp(argv[i - 1], "--n") == 0) options.n = parse_dimension(value, "N");
        else if (strcmp(argv[i - 1], "--a") == 0) options.a_path = value;
        else if (strcmp(argv[i - 1], "--b") == 0) options.b_path = value;
        else if (strcmp(argv[i - 1], "--c") == 0) options.c_path = value;
        else if (strcmp(argv[i - 1], "--template") == 0) options.template_dir = value;
        else usage(argv[0]);
    }
    if (options.m == 0 || options.k == 0 || options.n == 0 || options.a_path == NULL ||
        options.b_path == NULL || options.c_path == NULL) usage(argv[0]);
    return options;
}

static uint32_t checked_size(uint64_t value, const char *name) {
    if (value > UINT32_MAX) {
        fprintf(stderr, "%s exceeds the APUSYS 32-bit allocation limit\n", name);
        exit(2);
    }
    return (uint32_t)value;
}

static uint32_t align_up(uint32_t value, uint32_t alignment) {
    uint64_t aligned = ((uint64_t)value + alignment - 1) / alignment * alignment;
    return checked_size(aligned, "aligned buffer");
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

static void read_exact(const char *path, void *data, size_t size) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail(path);
    size_t done = 0;
    while (done < size) {
        ssize_t count = read(fd, (uint8_t *)data + done, size - done);
        if (count < 0) fail("read input");
        if (count == 0) break;
        done += (size_t)count;
    }
    uint8_t extra;
    ssize_t trailing = read(fd, &extra, 1);
    if (trailing < 0) fail("read input trailer");
    close(fd);
    if (done != size || trailing != 0) {
        fprintf(stderr, "%s has the wrong size (expected %zu bytes)\n", path, size);
        exit(2);
    }
}

static void write_exact(const char *path, const void *data, size_t size) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (fd < 0) fail(path);
    size_t done = 0;
    while (done < size) {
        ssize_t count = write(fd, (const uint8_t *)data + done, size - done);
        if (count < 0) fail("write output");
        done += (size_t)count;
    }
    if (close(fd) < 0) fail("close output");
}

static void load_template(const char *directory, const char *name, void *data, size_t size) {
    char path[512];
    int length = snprintf(path, sizeof(path), "%s/%s", directory, name);
    if (length < 0 || (size_t)length >= sizeof(path)) {
        fprintf(stderr, "template path is too long\n");
        exit(2);
    }
    read_exact(path, data, size);
}

static void validate_template_shape(const char *directory, uint32_t k, uint32_t n) {
    char path[512];
    int length = snprintf(path, sizeof(path), "%s/shape.txt", directory);
    if (length < 0 || (size_t)length >= sizeof(path)) {
        fprintf(stderr, "template path is too long\n");
        exit(2);
    }
    FILE *file = fopen(path, "r");
    if (file == NULL) fail(path);
    uint32_t template_k = 0;
    uint32_t template_n = 0;
    int fields = fscanf(file, "%" SCNu32 " %" SCNu32, &template_k, &template_n);
    fclose(file);
    if (fields != 2 || template_k != k || template_n != n) {
        fprintf(stderr,
                "template shape mismatch: requested K=%u N=%u, template has K=%u N=%u\n",
                k, n, template_k, template_n);
        exit(2);
    }
}

static void put_u32(uint8_t *data, size_t offset, uint32_t value) {
    memcpy(data + offset, &value, sizeof(value));
}

static void pack_weights(struct apu_buffer *packed, const uint8_t *b, uint32_t k,
                         uint32_t n, uint32_t header_size, uint32_t block_stride) {
    sync_buffer(packed->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(packed->data, 0, packed->size);
    uint8_t *weights = packed->data + header_size;
    memset(weights, 128, (size_t)(k / 4) * block_stride);
    for (uint32_t column = 0; column < n; ++column) {
        int64_t sum = 0;
        for (uint32_t inner = 0; inner < k; ++inner) {
            uint8_t value = b[(size_t)inner * n + column];
            weights[(size_t)(inner / 4) * block_stride + (size_t)column * 4 + inner % 4] =
                value;
            sum += (int32_t)value - 128;
        }
        int64_t correction64 = -128 * sum;
        if (correction64 < INT32_MIN || correction64 > INT32_MAX) {
            fprintf(stderr, "weight zero-point correction overflow at column %u\n", column);
            exit(2);
        }
        int32_t correction = (int32_t)correction64;
        memcpy(packed->data + (size_t)column * sizeof(correction), &correction,
               sizeof(correction));
    }
    sync_buffer(packed->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}

int main(int argc, char **argv) {
    _Static_assert(sizeof(union mdw_mem_args) == 40, "memory ABI mismatch");
    _Static_assert(sizeof(struct mdw_subcmd_cmdbuf) == 24, "buffer ABI mismatch");
    _Static_assert(sizeof(struct mdw_subcmd_info) == 72, "subcommand ABI mismatch");
    _Static_assert(sizeof(union mdw_cmd_args) == 96, "command ABI mismatch");

    struct options options = parse_options(argc, argv);
    if (options.k % 16 != 0) {
        fprintf(stderr, "K=%u is not supported by the MDLA-only path; K must be a multiple of 16\n",
                options.k);
        return 2;
    }

    uint64_t a_size64 = (uint64_t)options.m * options.k;
    uint64_t b_size64 = (uint64_t)options.k * options.n;
    uint64_t c_size64 = (uint64_t)options.m * options.n;
    size_t a_size = checked_size(a_size64, "A");
    size_t b_size = checked_size(b_size64, "B");
    size_t c_size = checked_size(c_size64, "C");
    uint8_t *a = malloc(a_size);
    uint8_t *b = malloc(b_size);
    uint8_t *c = malloc(c_size);
    if (a == NULL || b == NULL || c == NULL) fail("host matrix allocation");
    read_exact(options.a_path, a, a_size);
    read_exact(options.b_path, b, b_size);

    char default_template[256];
    if (options.template_dir == NULL) {
        int length = snprintf(default_template, sizeof(default_template),
                              "/tmp/apusys-templates/k%" PRIu32 "n%" PRIu32,
                              options.k, options.n);
        if (length < 0 || (size_t)length >= sizeof(default_template)) return 2;
        options.template_dir = default_template;
    }

    uint8_t mdla_template[320];
    union mdw_cmd_args command_template;
    struct mdw_subcmd_info subcommand;
    validate_template_shape(options.template_dir, options.k, options.n);
    load_template(options.template_dir, "mdla-command.bin", mdla_template,
                  sizeof(mdla_template));
    load_template(options.template_dir, "command.bin", &command_template,
                  sizeof(command_template));
    load_template(options.template_dir, "subcommands.bin", &subcommand,
                  sizeof(subcommand));
    if (command_template.in.exec.num_subcmds != 1 || subcommand.type != 2 ||
        subcommand.num_cmdbufs != 3) {
        fprintf(stderr, "template is not a one-subcommand MDLA stream\n");
        return 2;
    }

    uint32_t header_size = align_up(checked_size((uint64_t)options.n * 4, "bias header"),
                                    256);
    uint32_t block_stride = header_size;
    uint32_t packed_size = align_up(checked_size((uint64_t)header_size +
                                                 (uint64_t)(options.k / 4) * block_stride,
                                                 "packed weights"), 4096);
    uint32_t input_size = align_up(options.k, 4096);
    uint32_t output_size = align_up(options.n, 4096);

    int apusys = open("/dev/apusys", O_RDWR | O_CLOEXEC);
    if (apusys < 0) fail("open /dev/apusys");
    struct apu_buffer weights = allocate_buffer(apusys, packed_size, 4096, true);
    struct apu_buffer input = allocate_buffer(apusys, input_size, 4096, true);
    struct apu_buffer output = allocate_buffer(apusys, output_size, 4096, true);
    struct apu_buffer mdla_info = allocate_buffer(apusys, 32, 256, false);
    struct apu_buffer mdla_status = allocate_buffer(apusys, 16, 256, false);
    struct apu_buffer mdla_command = allocate_buffer(apusys, 320, 256, false);
    struct apu_buffer exec_info = allocate_buffer(apusys, 64, 256, false);

    pack_weights(&weights, b, options.k, options.n, header_size, block_stride);
    sync_buffer(mdla_info.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(mdla_info.data, 0, mdla_info.size);
    sync_buffer(mdla_info.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    sync_buffer(mdla_status.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(mdla_status.data, 0, mdla_status.size);
    sync_buffer(mdla_status.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    sync_buffer(exec_info.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(exec_info.data, 0, exec_info.size);
    sync_buffer(exec_info.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    sync_buffer(mdla_command.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memcpy(mdla_command.data, mdla_template, sizeof(mdla_template));
    put_u32(mdla_command.data, 0x48, (uint32_t)(weights.dva >> 4));
    put_u32(mdla_command.data, 0x74,
            (uint32_t)((weights.dva + header_size) >> 4));
    put_u32(mdla_command.data, 0x98, (uint32_t)(input.dva >> 4));
    put_u32(mdla_command.data, 0x114, (uint32_t)(output.dva >> 4));
    sync_buffer(mdla_command.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    struct mdw_subcmd_cmdbuf buffers[] = {
        {(uint64_t)mdla_info.fd, 32, 256, MDW_CB_IN},
        {(uint64_t)mdla_status.fd, 16, 256, MDW_CB_OUT},
        {(uint64_t)mdla_command.fd, 320, 256, MDW_CB_IN},
    };
    subcommand.cmdbufs = (uint64_t)(uintptr_t)buffers;
    const uint8_t adjacency = 0;

    for (uint32_t row = 0; row < options.m; ++row) {
        sync_buffer(input.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        memcpy(input.data, a + (size_t)row * options.k, options.k);
        sync_buffer(input.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

        union mdw_cmd_args command = command_template;
        command.in.exec.uid = (uint64_t)(uintptr_t)&command;
        command.in.exec.subcmd_infos = (uint64_t)(uintptr_t)&subcommand;
        command.in.exec.adj_matrix = (uint64_t)(uintptr_t)&adjacency;
        command.in.exec.fence = 0;
        command.in.exec.exec_infos = (uint64_t)exec_info.fd;
        if (ioctl(apusys, APU_MDW_IOCTL_CMD, &command) < 0) fail("APUSYS command submit");

        int fence = (int)command.out.fence;
        struct pollfd wait_fence = {.fd = fence, .events = POLLIN};
        int poll_result = poll(&wait_fence, 1, 30000);
        if (poll_result <= 0) {
            if (poll_result == 0) errno = ETIMEDOUT;
            fail("APUSYS command fence");
        }
        close(fence);

        sync_buffer(output.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        memcpy(c + (size_t)row * options.n, output.data, options.n);
        sync_buffer(output.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        if ((row + 1) % 32 == 0 || row + 1 == options.m) {
            fprintf(stderr, "completed row %u/%u\n", row + 1, options.m);
        }
    }

    write_exact(options.c_path, c, c_size);
    close(apusys);
    free(a);
    free(b);
    free(c);
    return 0;
}
