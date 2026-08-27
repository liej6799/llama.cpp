#include "mtk-ops.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {

constexpr uint32_t MDLA_BINARY_COMMAND_SIZE = 192;

struct dma_buffer_deleter {
    void operator()(mtk_dma_buffer * buffer) const {
        mtk_dma_buffer_free(buffer);
    }
};

using dma_buffer_ptr = std::unique_ptr<mtk_dma_buffer, dma_buffer_deleter>;

uint32_t align_up(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

void put_u32(uint8_t * data, size_t offset, uint32_t value) {
    std::memcpy(data + offset, &value, sizeof(value));
}

uint32_t task_mode(uint32_t elements) {
    if (elements == 16) {
        return 2;
    }
    if (elements == 32) {
        return 0x00010002;
    }
    return 0x00030002;
}

uint32_t operation_config(mtk_op op) {
    switch (op) {
        case MTK_OP_MUL: return 0x00004408;
        case MTK_OP_ADD: return 0x00004405;
        case MTK_OP_SUB: return 0x00004406;
    }
    return 0;
}

bool build_binary_command(
        uint8_t * command,
        mtk_op op,
        uint32_t elements,
        uint64_t input0_dva,
        uint64_t input1_dva,
        uint64_t output_dva) {
    if (command == nullptr || operation_config(op) == 0 || elements < 16 || elements > 1024 || elements % 16 != 0) {
        return false;
    }

    // The MDLA SUB command consumes its two input addresses in reverse order.
    if (op == MTK_OP_SUB) {
        const uint64_t tmp = input0_dva;
        input0_dva = input1_dva;
        input1_dva = tmp;
    }

    const uint32_t groups = elements / 8;
    const bool large_task = elements > 512;
    std::memset(command, 0, MDLA_BINARY_COMMAND_SIZE);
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
    put_u32(command, 0x40, static_cast<uint32_t>(input0_dva >> 4));
    put_u32(command, 0x48, 0xa5002189);
    put_u32(command, 0x4c, 0x00004001);
    put_u32(command, 0x50, large_task ? 0x00100181 : 0x00100081);
    put_u32(command, 0x54, task_mode(elements));
    put_u32(command, 0x58, static_cast<uint32_t>(input1_dva >> 4));
    put_u32(command, 0x5c, groups);
    put_u32(command, 0x60, elements);
    put_u32(command, 0x64, elements);
    put_u32(command, 0x68, UINT32_MAX);
    put_u32(command, 0x6c, UINT32_MAX);
    put_u32(command, 0x70, 0xa5003284);
    put_u32(command, 0x74, 0x00001951);
    put_u32(command, 0x78, operation_config(op));
    put_u32(command, 0x7c, large_task ? 0x007a1804 : 0x00790804);
    put_u32(command, 0x80, 0x00000011);
    put_u32(command, 0x84, 0xa500448d);
    put_u32(command, 0x88, 0x000020c1);
    put_u32(command, 0x8c, large_task ? 0x000000f4 : 0x000000f2);
    put_u32(command, 0x90, UINT32_MAX);
    put_u32(command, 0x94, UINT32_MAX);
    put_u32(command, 0x98, static_cast<uint32_t>(output_dva >> 4));
    put_u32(command, 0x9c, groups);
    put_u32(command, 0xa0, elements);
    put_u32(command, 0xa4, elements);
    put_u32(command, 0xa8, 0x0000000f);
    put_u32(command, 0xac, UINT32_MAX);
    put_u32(command, 0xb0, groups);
    put_u32(command, 0xb4, UINT32_MAX);
    put_u32(command, 0xb8, UINT32_MAX);
    return true;
}

} // namespace

bool op_binary(const mtk_binary_context * op_context) {
    if (op_context == nullptr || op_context->dma == nullptr || op_context->src0 == nullptr ||
        op_context->src1 == nullptr || op_context->dst == nullptr || op_context->elements == 0 ||
        op_context->elements > 1024 || operation_config(op_context->op) == 0) {
        return false;
    }

    const uint32_t device_elements = align_up(op_context->elements, 16);
    const size_t host_tensor_size = static_cast<size_t>(op_context->elements) * sizeof(uint16_t);
    const uint32_t tensor_size = align_up(device_elements * sizeof(uint16_t), 4096);

    dma_buffer_ptr input0(mtk_dma_buffer_alloc(op_context->dma, tensor_size, 4096, true));
    dma_buffer_ptr input1(mtk_dma_buffer_alloc(op_context->dma, tensor_size, 4096, true));
    dma_buffer_ptr output(mtk_dma_buffer_alloc(op_context->dma, tensor_size, 4096, true));
    dma_buffer_ptr mdla_info(mtk_dma_buffer_alloc(op_context->dma, 32, 256, false));
    dma_buffer_ptr mdla_status(mtk_dma_buffer_alloc(op_context->dma, 16, 256, false));
    dma_buffer_ptr mdla_command(mtk_dma_buffer_alloc(op_context->dma, MDLA_BINARY_COMMAND_SIZE, 256, false));
    dma_buffer_ptr exec_info(mtk_dma_buffer_alloc(op_context->dma, 64, 256, false));
    if (!input0 || !input1 || !output || !mdla_info || !mdla_status || !mdla_command || !exec_info) {
        return false;
    }

    uint8_t command[MDLA_BINARY_COMMAND_SIZE];
    if (!build_binary_command(
                command,
                op_context->op,
                device_elements,
                mtk_dma_buffer_device_address(input0.get()),
                mtk_dma_buffer_device_address(input1.get()),
                mtk_dma_buffer_device_address(output.get())) ||
        !mtk_dma_buffer_write(input0.get(), op_context->src0, host_tensor_size) ||
        !mtk_dma_buffer_write(input1.get(), op_context->src1, host_tensor_size) ||
        !mtk_dma_buffer_write(output.get(), nullptr, 0) ||
        !mtk_dma_buffer_write(mdla_info.get(), nullptr, 0) ||
        !mtk_dma_buffer_write(mdla_status.get(), nullptr, 0) ||
        !mtk_dma_buffer_write(mdla_command.get(), command, sizeof(command)) ||
        !mtk_dma_buffer_write(exec_info.get(), nullptr, 0)) {
        return false;
    }

    const mtk_dma_command_buffer command_buffers[] = {
        {mdla_info.get(), 32, 256, MTK_DMA_INPUT},
        {mdla_status.get(), 16, 256, MTK_DMA_OUTPUT},
        {mdla_command.get(), MDLA_BINARY_COMMAND_SIZE, 256, MTK_DMA_INPUT},
    };
    if (!mtk_dma_submit(
                op_context->dma,
                command_buffers,
                sizeof(command_buffers) / sizeof(command_buffers[0]),
                exec_info.get())) {
        return false;
    }

    return mtk_dma_buffer_read(output.get(), op_context->dst, host_tensor_size);
}
