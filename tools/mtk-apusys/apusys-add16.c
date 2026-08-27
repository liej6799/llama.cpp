#include "mtk-dma.h"

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { MDLA_BINARY_COMMAND_SIZE = 192 };

struct options {
    uint32_t elements;
    const char * input0_path;
    const char * input1_path;
    const char * output_path;
};

static void fail(const char * operation) {
    fprintf(stderr, "%s: %s\n", operation, strerror(errno));
    exit(1);
}

static void usage(const char * program) {
    fprintf(stderr,
            "Usage: %s --elements N --input0 INPUT0.f16 --input1 INPUT1.f16 "
            "--output OUTPUT.f16\n",
            program);
    exit(2);
}

static uint32_t parse_elements(const char * text) {
    char * end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value == 0 || value > 1024) {
        fprintf(stderr, "elements must be in the range 1..1024\n");
        exit(2);
    }
    return (uint32_t) value;
}

static struct options parse_options(int argc, char ** argv) {
    struct options options = {0};
    for (int i = 1; i < argc; ++i) {
        if (i + 1 >= argc) {
            usage(argv[0]);
        }
        const char * value = argv[++i];
        if (strcmp(argv[i - 1], "--elements") == 0) {
            options.elements = parse_elements(value);
        } else if (strcmp(argv[i - 1], "--input0") == 0) {
            options.input0_path = value;
        } else if (strcmp(argv[i - 1], "--input1") == 0) {
            options.input1_path = value;
        } else if (strcmp(argv[i - 1], "--output") == 0) {
            options.output_path = value;
        } else {
            usage(argv[0]);
        }
    }
    if (options.elements == 0 || options.input0_path == NULL || options.input1_path == NULL ||
        options.output_path == NULL) {
        usage(argv[0]);
    }
    return options;
}

static uint32_t align_up(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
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

static uint32_t task_mode(uint32_t elements) {
    if (elements == 16) {
        return 2;
    }
    if (elements == 32) {
        return 0x00010002;
    }
    return 0x00030002;
}

static void build_mdla_command(
        uint8_t * command, uint32_t elements, uint64_t input0_dva, uint64_t input1_dva, uint64_t output_dva) {
    uint32_t groups = elements / 8;
    bool large_task = elements > 512;
    memset(command, 0, MDLA_BINARY_COMMAND_SIZE);
    put_u32(command, 0x00, 0xa500000a);
    put_u32(command, 0x04, 0x00010001);
    put_u32(command, 0x08, 0x00010001);
    put_u32(command, 0x0c, 0x06c00000 | elements);
    put_u32(command, 0x14, 0x00010001);
    put_u32(command, 0x18, elements << 16);
    put_u32(command, 0x20, 0x00010001);
    put_u32(command, 0x24, 0x00010000);
    put_u32(command, 0x28, 0x0000012f);
    put_u32(command, 0x2c, 0xa5001086);
    put_u32(command, 0x30, 0x00900451);
    put_u32(command, 0x34, 0x00000004);
    put_u32(command, 0x38, (elements << 16) | 0x1b);
    put_u32(command, 0x3c, 0x00000005);
    put_u32(command, 0x40, (uint32_t) (input0_dva >> 4));
    put_u32(command, 0x48, 0xa5002189);
    put_u32(command, 0x4c, 0x00004001);
    put_u32(command, 0x50, large_task ? 0x00100181 : 0x00100081);
    put_u32(command, 0x54, task_mode(elements));
    put_u32(command, 0x58, (uint32_t) (input1_dva >> 4));
    put_u32(command, 0x5c, groups);
    put_u32(command, 0x60, elements);
    put_u32(command, 0x64, elements);
    put_u32(command, 0x68, UINT32_MAX);
    put_u32(command, 0x6c, UINT32_MAX);
    put_u32(command, 0x70, 0xa5003284);
    put_u32(command, 0x74, 0x00001951);
    put_u32(command, 0x78, 0x00004405);
    put_u32(command, 0x7c, large_task ? 0x007a1804 : 0x00790804);
    put_u32(command, 0x80, 0x00000011);
    put_u32(command, 0x84, 0xa500448d);
    put_u32(command, 0x88, 0x000020c1);
    put_u32(command, 0x8c, large_task ? 0x000000f4 : 0x000000f2);
    put_u32(command, 0x90, UINT32_MAX);
    put_u32(command, 0x94, UINT32_MAX);
    put_u32(command, 0x98, (uint32_t) (output_dva >> 4));
    put_u32(command, 0x9c, groups);
    put_u32(command, 0xa0, elements);
    put_u32(command, 0xa4, elements);
    put_u32(command, 0xa8, 0x0000000f);
    put_u32(command, 0xac, UINT32_MAX);
    put_u32(command, 0xb0, groups);
    put_u32(command, 0xb4, UINT32_MAX);
    put_u32(command, 0xb8, UINT32_MAX);
}

int main(int argc, char ** argv) {
    struct options options = parse_options(argc, argv);
    uint32_t device_elements = align_up(options.elements, 16);
    size_t host_tensor_size = (size_t) options.elements * sizeof(uint16_t);
    uint32_t tensor_size = align_up(device_elements * sizeof(uint16_t), 4096);
    uint8_t * input0_data = malloc(host_tensor_size);
    uint8_t * input1_data = malloc(host_tensor_size);
    uint8_t * output_data = malloc(host_tensor_size);
    if (input0_data == NULL || input1_data == NULL || output_data == NULL) {
        fail("host tensor allocation");
    }
    read_exact(options.input0_path, input0_data, host_tensor_size);
    read_exact(options.input1_path, input1_data, host_tensor_size);

    mtk_dma_context * dma = mtk_dma_init();
    if (dma == NULL) {
        fail("APUSYS setup");
    }
    mtk_dma_buffer * input0 = mtk_dma_buffer_alloc(dma, tensor_size, 4096, true);
    mtk_dma_buffer * input1 = mtk_dma_buffer_alloc(dma, tensor_size, 4096, true);
    mtk_dma_buffer * output = mtk_dma_buffer_alloc(dma, tensor_size, 4096, true);
    mtk_dma_buffer * mdla_info = mtk_dma_buffer_alloc(dma, 32, 256, false);
    mtk_dma_buffer * mdla_status = mtk_dma_buffer_alloc(dma, 16, 256, false);
    mtk_dma_buffer * mdla_command = mtk_dma_buffer_alloc(dma, MDLA_BINARY_COMMAND_SIZE, 256, false);
    mtk_dma_buffer * exec_info = mtk_dma_buffer_alloc(dma, 64, 256, false);
    if (input0 == NULL || input1 == NULL || output == NULL || mdla_info == NULL || mdla_status == NULL ||
        mdla_command == NULL || exec_info == NULL) {
        fail("APUSYS setup");
    }

    uint8_t command[MDLA_BINARY_COMMAND_SIZE];
    build_mdla_command(
        command,
        device_elements,
        mtk_dma_buffer_device_address(input0),
        mtk_dma_buffer_device_address(input1),
        mtk_dma_buffer_device_address(output));
    if (!mtk_dma_buffer_write(input0, input0_data, host_tensor_size) ||
        !mtk_dma_buffer_write(input1, input1_data, host_tensor_size) ||
        !mtk_dma_buffer_write(output, NULL, 0) || !mtk_dma_buffer_write(mdla_info, NULL, 0) ||
        !mtk_dma_buffer_write(mdla_status, NULL, 0) ||
        !mtk_dma_buffer_write(mdla_command, command, sizeof(command)) ||
        !mtk_dma_buffer_write(exec_info, NULL, 0)) {
        fail("APUSYS buffer initialization");
    }

    const mtk_dma_command_buffer command_buffers[] = {
        {mdla_info, 32, 256, MTK_DMA_INPUT},
        {mdla_status, 16, 256, MTK_DMA_OUTPUT},
        {mdla_command, MDLA_BINARY_COMMAND_SIZE, 256, MTK_DMA_INPUT},
    };
    if (!mtk_dma_submit_timeout(
            dma, command_buffers, sizeof(command_buffers) / sizeof(command_buffers[0]), exec_info, 30000) ||
        !mtk_dma_buffer_read(output, output_data, host_tensor_size)) {
        fail("APUSYS FP16 ADD");
    }
    write_exact(options.output_path, output_data, host_tensor_size);

    mtk_dma_buffer_free(exec_info);
    mtk_dma_buffer_free(mdla_command);
    mtk_dma_buffer_free(mdla_status);
    mtk_dma_buffer_free(mdla_info);
    mtk_dma_buffer_free(output);
    mtk_dma_buffer_free(input1);
    mtk_dma_buffer_free(input0);
    mtk_dma_free(dma);
    free(input0_data);
    free(input1_data);
    free(output_data);
    return 0;
}
