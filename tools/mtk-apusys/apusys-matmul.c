#include "mtk-dma.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { MDLA_MATMUL_COMMAND_SIZE = 320 };

struct options {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    double multiplier;
    const char * a_path;
    const char * b_path;
    const char * c_path;
    bool queue_two;
};

static void fail(const char * operation) {
    fprintf(stderr, "%s: %s\n", operation, strerror(errno));
    exit(1);
}

static void usage(const char * program) {
    fprintf(stderr,
            "Usage: %s --m M --k K --n N [--multiplier SCALE] [--queue-two] "
            "--a A.u8 --b B.u8 --c C.u8\n",
            program);
    exit(2);
}

static double parse_multiplier(const char * text) {
    char * end = NULL;
    errno = 0;
    double value = strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !isfinite(value) || value <= 0.0) {
        fprintf(stderr, "invalid requantization multiplier: %s\n", text);
        exit(2);
    }
    return value;
}

static uint32_t parse_dimension(const char * text, const char * name) {
    char * end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value == 0 || value > UINT32_MAX) {
        fprintf(stderr, "invalid %s dimension: %s\n", name, text);
        exit(2);
    }
    return (uint32_t) value;
}

static struct options parse_options(int argc, char ** argv) {
    struct options options = {.multiplier = 1.0};
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--queue-two") == 0) {
            options.queue_two = true;
            continue;
        }
        if (i + 1 >= argc) {
            usage(argv[0]);
        }
        const char * value = argv[++i];
        if (strcmp(argv[i - 1], "--m") == 0) {
            options.m = parse_dimension(value, "M");
        } else if (strcmp(argv[i - 1], "--k") == 0) {
            options.k = parse_dimension(value, "K");
        } else if (strcmp(argv[i - 1], "--n") == 0) {
            options.n = parse_dimension(value, "N");
        } else if (strcmp(argv[i - 1], "--multiplier") == 0) {
            options.multiplier = parse_multiplier(value);
        } else if (strcmp(argv[i - 1], "--a") == 0) {
            options.a_path = value;
        } else if (strcmp(argv[i - 1], "--b") == 0) {
            options.b_path = value;
        } else if (strcmp(argv[i - 1], "--c") == 0) {
            options.c_path = value;
        } else {
            usage(argv[0]);
        }
    }
    if (options.m == 0 || options.k == 0 || options.n == 0 || options.a_path == NULL ||
        options.b_path == NULL || options.c_path == NULL) {
        usage(argv[0]);
    }
    return options;
}

static uint32_t checked_size(uint64_t value, const char * name) {
    if (value > UINT32_MAX) {
        fprintf(stderr, "%s exceeds the APUSYS 32-bit allocation limit\n", name);
        exit(2);
    }
    return (uint32_t) value;
}

static uint32_t align_up(uint32_t value, uint32_t alignment) {
    uint64_t aligned = ((uint64_t) value + alignment - 1) / alignment * alignment;
    return checked_size(aligned, "aligned buffer");
}

static void read_exact(const char * path, void * data, size_t size) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fail(path);
    }
    size_t done = 0;
    while (done < size) {
        ssize_t count = read(fd, (uint8_t *) data + done, size - done);
        if (count < 0) {
            fail("read input");
        }
        if (count == 0) {
            break;
        }
        done += (size_t) count;
    }
    uint8_t extra;
    ssize_t trailing = read(fd, &extra, 1);
    if (trailing < 0) {
        fail("read input trailer");
    }
    close(fd);
    if (done != size || trailing != 0) {
        fprintf(stderr, "%s has the wrong size (expected %zu bytes)\n", path, size);
        exit(2);
    }
}

static void write_exact(const char * path, const void * data, size_t size) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (fd < 0) {
        fail(path);
    }
    size_t done = 0;
    while (done < size) {
        ssize_t count = write(fd, (const uint8_t *) data + done, size - done);
        if (count < 0) {
            fail("write output");
        }
        done += (size_t) count;
    }
    if (close(fd) < 0) {
        fail("close output");
    }
}

static void put_u32(uint8_t * data, size_t offset, uint32_t value) {
    memcpy(data + offset, &value, sizeof(value));
}

static void encode_requantization(double multiplier, uint32_t * shift, uint32_t * fraction) {
    int exponent;
    double significand = frexp(multiplier, &exponent);
    int power = exponent - 1;
    int64_t fixed = llround(significand * 2.0 * (double) (1ULL << 30));
    if (fixed == (1LL << 31)) {
        fixed >>= 1;
        ++power;
    }
    if (power < -32 || power > 31 || fixed < (1LL << 30) || fixed >= (1LL << 31)) {
        fprintf(stderr, "requantization multiplier is outside the derived MDLA range\n");
        exit(2);
    }
    *shift = 0x20000000U | ((0x7e8U - (uint32_t) (power * 0x20)) & 0x7ffU);
    *fraction = (uint32_t) fixed;
}

static void build_mdla_command(
        uint8_t * command,
        uint32_t k,
        uint32_t n,
        uint32_t header_size,
        double multiplier,
        uint64_t weights_dva,
        uint64_t input_dva,
        uint64_t output_dva) {
    memset(command, 0, MDLA_MATMUL_COMMAND_SIZE);
    put_u32(command, 0x000, 0xa500000a);
    put_u32(command, 0x004, 0x00010001);
    put_u32(command, 0x008, 0x00010001);
    put_u32(command, 0x014, 0x00010001);
    put_u32(command, 0x020, 0x00010001);
    put_u32(command, 0x024, 0x00010000);
    put_u32(command, 0x028, 0x0000012f);
    put_u32(command, 0x02c, 0xa5001087);
    put_u32(command, 0x04c, 0xa5002118);
    put_u32(command, 0x050, 0x08000151);
    put_u32(command, 0x054, 0x00800222);
    put_u32(command, 0x058, 0x00000080);
    put_u32(command, 0x090, 0x00000002);
    put_u32(command, 0x0b0, 0xa5003213);
    put_u32(command, 0x0b4, 0x01184011);
    put_u32(command, 0x0b8, 0x00000068);
    put_u32(command, 0x0bc, 0x00000021);
    put_u32(command, 0x0c0, 0x00000002);
    put_u32(command, 0x0e8, 0x00400300);
    put_u32(command, 0x0f0, 0x0000002a);
    uint32_t requant_shift;
    uint32_t requant_fraction;
    encode_requantization(multiplier, &requant_shift, &requant_fraction);
    put_u32(command, 0x0f4, requant_shift);
    put_u32(command, 0x0f8, 0x000004f0);
    put_u32(command, 0x0fc, requant_fraction);
    put_u32(command, 0x100, 0xa500448d);
    put_u32(command, 0x104, 0x000020c1);
    put_u32(command, 0x108, 0x000000f0);
    put_u32(command, 0x10c, UINT32_MAX);
    put_u32(command, 0x110, UINT32_MAX);
    put_u32(command, 0x124, 0x0000000f);
    put_u32(command, 0x128, UINT32_MAX);
    put_u32(command, 0x130, UINT32_MAX);
    put_u32(command, 0x134, UINT32_MAX);

    uint32_t n_ramp = n > 512 ? n - 512 : 0;
    if (n_ramp > 512) {
        n_ramp = 512;
    }
    bool large_n = n > 2048;
    uint32_t tile_size = align_up(checked_size((uint64_t) k * 16, "K tile"), 4096);
    uint32_t tile_a = 0x230e3005 + (k << 14);
    uint32_t tile_b = 0x0030e300 + (k << 10);
    if (k >= 976 && k <= 1984) {
        tile_size += 0x00300300;
        tile_a += 0x03003000;
        tile_b += 0x00300300;
    }

    put_u32(command, 0x00c, 0x04800000 | n);
    put_u32(command, 0x018, 0x02000000 | n_ramp);
    put_u32(command, 0x030, large_n ? 0x00804221 : 0x00804231);
    put_u32(command, 0x038, n << 16);
    put_u32(command, 0x03c, large_n ? 0x00010002 : 0x00000002);
    put_u32(command, 0x048, (uint32_t) (weights_dva >> 4));
    put_u32(command, 0x064, k);
    put_u32(command, 0x068, 0x08000000 | tile_size);
    put_u32(command, 0x06c, k);
    put_u32(command, 0x070, tile_a);
    put_u32(command, 0x074, (uint32_t) ((weights_dva + header_size) >> 4));
    put_u32(command, 0x078, (k / 4) * (header_size / 256));
    put_u32(command, 0x07c, k / 4);
    put_u32(command, 0x080, 0x02000000 | k);
    put_u32(command, 0x084, 0x00010000 | n);
    put_u32(command, 0x098, (uint32_t) (input_dva >> 4));
    put_u32(command, 0x09c, k);
    put_u32(command, 0x0a0, k);
    put_u32(command, 0x0a4, k);
    put_u32(command, 0x0cc, n << 8);
    put_u32(command, 0x0d0, tile_size);
    put_u32(command, 0x0d4, tile_b);
    put_u32(command, 0x0d8, k);
    put_u32(command, 0x0dc, k);
    put_u32(command, 0x0e4, large_n ? 0x00001000 : 0x00200000);
    put_u32(command, 0x114, (uint32_t) (output_dva >> 4));
    put_u32(command, 0x118, n / 16);
    put_u32(command, 0x11c, n);
    put_u32(command, 0x120, n);
    put_u32(command, 0x12c, n);
}

static void pack_weights(
        mtk_dma_buffer * packed,
        const uint8_t * b,
        uint32_t source_k,
        uint32_t source_n,
        uint32_t device_k,
        uint32_t header_size) {
    void * mapped_data;
    size_t mapped_size;
    if (!mtk_dma_buffer_begin_write(packed, &mapped_data, &mapped_size)) {
        fail("packed weight mapping");
    }

    uint8_t * packed_data = mapped_data;
    memset(packed_data, 0, mapped_size);
    uint8_t * weights = packed_data + header_size;
    memset(weights, 128, (size_t) (device_k / 4) * header_size);
    uint32_t k_groups = device_k / 4;
    uint32_t channel_tiles = header_size / 64;
    uint32_t channel_super_stride = header_size / 256;
    for (uint32_t column = 0; column < source_n; ++column) {
        int64_t sum = 0;
        for (uint32_t inner = 0; inner < source_k; ++inner) {
            uint8_t value = b[(size_t) inner * source_n + column];
            uint32_t column_group = column / 4;
            uint32_t channel_tile = column_group / 4;
            uint32_t permuted_tile = (channel_tile % 4) * channel_super_stride + channel_tile / 4;
            size_t reordered_group = (size_t) (column_group % 4) * channel_tiles + permuted_tile;
            size_t tile = reordered_group * k_groups + inner / 4;
            weights[tile * 16 + (column % 4) * 4 + inner % 4] = value;
            sum += (int32_t) value - 128;
        }
        int64_t correction64 = -128 * sum;
        if (correction64 < INT32_MIN || correction64 > INT32_MAX) {
            fprintf(stderr, "weight zero-point correction overflow at column %u\n", column);
            exit(2);
        }
        int32_t correction = (int32_t) correction64;
        memcpy(packed_data + (size_t) column * sizeof(correction), &correction, sizeof(correction));
    }
    if (!mtk_dma_buffer_end_write(packed)) {
        fail("packed weight synchronization");
    }
}

int main(int argc, char ** argv) {
    struct options options = parse_options(argc, argv);
    if (options.k > 4096 || options.n > 11008) {
        fprintf(stderr, "supported dimensions are K<=4096 and N<=11008\n");
        return 2;
    }
    uint32_t device_k = align_up(options.k, 16);
    uint32_t device_n = align_up(options.n, 16);
    if (device_k != options.k || device_n != options.n) {
        fprintf(stderr, "padding K=%u->%u N=%u->%u with zero point 128\n",
                options.k, device_k, options.n, device_n);
    }

    size_t a_size = checked_size((uint64_t) options.m * options.k, "A");
    size_t b_size = checked_size((uint64_t) options.k * options.n, "B");
    size_t c_size = checked_size((uint64_t) options.m * options.n, "C");
    uint8_t * a = malloc(a_size);
    uint8_t * b = malloc(b_size);
    uint8_t * c = malloc(c_size);
    uint8_t * queued_c = options.queue_two ? malloc(c_size) : NULL;
    if (a == NULL || b == NULL || c == NULL || (options.queue_two && queued_c == NULL)) {
        fail("host matrix allocation");
    }
    read_exact(options.a_path, a, a_size);
    read_exact(options.b_path, b, b_size);

    uint32_t header_size = align_up(checked_size((uint64_t) device_n * 4, "bias header"), 256);
    uint32_t packed_size = align_up(checked_size(
            (uint64_t) header_size + (uint64_t) (device_k / 4) * header_size, "packed weights"), 4096);
    uint32_t input_size = align_up(device_k, 4096);
    uint32_t output_size = align_up(device_n, 4096);

    mtk_dma_context * dma = mtk_dma_init();
    if (dma == NULL) {
        fail("APUSYS setup");
    }
    mtk_dma_buffer * weights = mtk_dma_buffer_alloc(dma, packed_size, 4096, true);
    mtk_dma_buffer * input = mtk_dma_buffer_alloc(dma, input_size, 4096, true);
    mtk_dma_buffer * output = mtk_dma_buffer_alloc(dma, output_size, 4096, true);
    mtk_dma_buffer * queued_output = options.queue_two ?
        mtk_dma_buffer_alloc(dma, output_size, 4096, true) : NULL;
    mtk_dma_buffer * mdla_info = mtk_dma_buffer_alloc(dma, 32, 256, false);
    mtk_dma_buffer * mdla_status = mtk_dma_buffer_alloc(dma, 16, 256, false);
    mtk_dma_buffer * queued_status = options.queue_two ?
        mtk_dma_buffer_alloc(dma, 16, 256, false) : NULL;
    mtk_dma_buffer * mdla_command = mtk_dma_buffer_alloc(dma, MDLA_MATMUL_COMMAND_SIZE, 256, false);
    mtk_dma_buffer * queued_command = options.queue_two ?
        mtk_dma_buffer_alloc(dma, MDLA_MATMUL_COMMAND_SIZE, 256, false) : NULL;
    mtk_dma_buffer * exec_info = mtk_dma_buffer_alloc(dma, options.queue_two ? 96 : 64, 256, false);
    if (weights == NULL || input == NULL || output == NULL || mdla_info == NULL || mdla_status == NULL ||
        mdla_command == NULL || exec_info == NULL ||
        (options.queue_two && (queued_output == NULL || queued_status == NULL || queued_command == NULL))) {
        fail("APUSYS setup");
    }

    pack_weights(weights, b, options.k, options.n, device_k, header_size);
    uint8_t command[MDLA_MATMUL_COMMAND_SIZE];
    build_mdla_command(
        command,
        device_k,
        device_n,
        header_size,
        options.multiplier,
        mtk_dma_buffer_device_address(weights),
        mtk_dma_buffer_device_address(input),
        mtk_dma_buffer_device_address(output));
    uint8_t queued_command_data[MDLA_MATMUL_COMMAND_SIZE];
    if (options.queue_two) {
        build_mdla_command(
            queued_command_data,
            device_k,
            device_n,
            header_size,
            options.multiplier,
            mtk_dma_buffer_device_address(weights),
            mtk_dma_buffer_device_address(input),
            mtk_dma_buffer_device_address(queued_output));
    }
    if (!mtk_dma_buffer_write(mdla_info, NULL, 0) || !mtk_dma_buffer_write(mdla_status, NULL, 0) ||
        !mtk_dma_buffer_write(mdla_command, command, sizeof(command)) ||
        (options.queue_two && (!mtk_dma_buffer_write(queued_status, NULL, 0) ||
            !mtk_dma_buffer_write(queued_command, queued_command_data, sizeof(queued_command_data)))) ||
        !mtk_dma_buffer_write(exec_info, NULL, 0)) {
        fail("APUSYS command initialization");
    }

    const mtk_dma_command_buffer command_buffers[] = {
        {mdla_info, 32, 256, MTK_DMA_INPUT},
        {mdla_status, 16, 256, MTK_DMA_OUTPUT},
        {mdla_command, MDLA_MATMUL_COMMAND_SIZE, 256, MTK_DMA_INPUT},
    };
    const mtk_dma_command_buffer queued_command_buffers[] = {
        {mdla_info, 32, 256, MTK_DMA_INPUT},
        {queued_status, 16, 256, MTK_DMA_OUTPUT},
        {queued_command, MDLA_MATMUL_COMMAND_SIZE, 256, MTK_DMA_INPUT},
    };
    const mtk_dma_subcommand subcommands[] = {
        {command_buffers, sizeof(command_buffers) / sizeof(command_buffers[0])},
        {queued_command_buffers, sizeof(queued_command_buffers) / sizeof(queued_command_buffers[0])},
    };
    const uint8_t adjacency[] = {0, 0, 0, 0};
    for (uint32_t row = 0; row < options.m; ++row) {
        void * input_data;
        if (!mtk_dma_buffer_begin_write(input, &input_data, NULL)) {
            fail("input row mapping");
        }
        memset(input_data, 128, device_k);
        memcpy(input_data, a + (size_t) row * options.k, options.k);
        bool submitted = mtk_dma_buffer_end_write(input);
        if (submitted && options.queue_two) {
            submitted = mtk_dma_submit_subcommands_timeout(
                dma, subcommands, sizeof(subcommands) / sizeof(subcommands[0]), adjacency, exec_info, 30000);
        } else if (submitted) {
            submitted = mtk_dma_submit_timeout(
                dma, command_buffers, sizeof(command_buffers) / sizeof(command_buffers[0]), exec_info, 30000);
        }
        if (!submitted || !mtk_dma_buffer_read(output, c + (size_t) row * options.n, options.n) ||
            (options.queue_two && !mtk_dma_buffer_read(
                queued_output, queued_c + (size_t) row * options.n, options.n))) {
            fail("APUSYS matmul row");
        }
        if ((row + 1) % 32 == 0 || row + 1 == options.m) {
            fprintf(stderr, "completed row %u/%u\n", row + 1, options.m);
        }
    }

    if (options.queue_two) {
        if (memcmp(c, queued_c, c_size) != 0) {
            fprintf(stderr, "queued MDLA outputs differ\n");
            return 3;
        }
        fprintf(stderr, "verified two independent MDLA matmuls with one submission and one fence per row\n");
    }

    write_exact(options.c_path, c, c_size);
    mtk_dma_buffer_free(exec_info);
    mtk_dma_buffer_free(queued_command);
    mtk_dma_buffer_free(mdla_command);
    mtk_dma_buffer_free(queued_status);
    mtk_dma_buffer_free(mdla_status);
    mtk_dma_buffer_free(mdla_info);
    mtk_dma_buffer_free(queued_output);
    mtk_dma_buffer_free(output);
    mtk_dma_buffer_free(input);
    mtk_dma_buffer_free(weights);
    mtk_dma_free(dma);
    free(a);
    free(b);
    free(c);
    free(queued_c);
    return 0;
}
