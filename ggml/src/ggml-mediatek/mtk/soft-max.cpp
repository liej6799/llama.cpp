#include "mtk-ops.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <vector>

namespace {

#include "soft-max-command.inc"

constexpr uint32_t TENSOR_BUFFER_SIZE = 4096;

struct dma_buffer_deleter {
    void operator()(mtk_dma_buffer * buffer) const {
        mtk_dma_buffer_free(buffer);
    }
};

using dma_buffer_ptr = std::unique_ptr<mtk_dma_buffer, dma_buffer_deleter>;

void put_u32(uint8_t * data, size_t offset, uint32_t value) {
    std::memcpy(data + offset, &value, sizeof(value));
}

void put_u32(uint8_t * data, std::initializer_list<size_t> offsets, uint32_t value) {
    for (size_t offset : offsets) {
        put_u32(data, offset, value);
    }
}

bool encode_dva(uint64_t dva, uint32_t * encoded) {
    if ((dva & 0xf) != 0 || (dva >> 4) > UINT32_MAX) {
        return false;
    }
    *encoded = static_cast<uint32_t>(dva >> 4);
    return true;
}

uint32_t ceil_log2(uint32_t value) {
    uint32_t result = 0;
    for (uint32_t remaining = value - 1; remaining != 0; remaining >>= 1) {
        ++result;
    }
    return result;
}

bool build_soft_max_command(
        uint8_t * command,
        size_t * command_size,
        uint32_t width,
        uint64_t input_dva,
        uint64_t output_dva) {
    uint32_t input_address;
    uint32_t output_address;
    if (command == nullptr || command_size == nullptr || width == 0 || width > 128 ||
        !encode_dva(input_dva, &input_address) || !encode_dva(output_dva, &output_address)) {
        return false;
    }

    if (width == 1) {
        *command_size = sizeof(soft_max_width_1_command);
        std::memcpy(command, soft_max_width_1_command, *command_size);
        put_u32(command, {0x040, 0x058}, input_address);
        put_u32(command, 0x2a8, output_address);
        return true;
    }

    if (width <= 8) {
        *command_size = sizeof(soft_max_width_8_command);
        std::memcpy(command, soft_max_width_8_command, *command_size);
        const uint32_t half = (width + 1) / 2;

        put_u32(command, 0x00c, 0x06c00000 | width);
        put_u32(command, 0x018, width << 16);
        put_u32(command, 0x038, width <= 4 ? 0x00090002 : 0x00000002);
        put_u32(command, 0x048, (width + 3) / 4 * 4);
        put_u32(command, {0x06c, 0x0e0, 0x1bc, 0x29c, 0x2b0, 0x300, 0x420, 0x424, 0x430}, width);
        put_u32(command, {0x070, 0x080, 0x0e4, 0x1c0, 0x2a0, 0x304}, width * 8);
        put_u32(command, {0x090, 0x0a8, 0x168, 0x238, 0x2c8, 0x388, 0x444}, (width << 16) | 1);
        put_u32(command, {0x094, 0x0b4, 0x174, 0x220, 0x224, 0x244, 0x250, 0x2d4, 0x394, 0x440},
                0x00010000 | width);
        put_u32(command, 0x100, 0x00044403 + width * 0x40);
        put_u32(command, 0x320, 0x0004440a + width * 0x40);
        put_u32(command, {0x1fc, 0x270, 0x3dc}, half);
        put_u32(command, {0x200, 0x210, 0x274, 0x3e0}, half * 8);
        put_u32(command, 0x41c, width / 8);
        put_u32(command, 0x03c, input_address);
        put_u32(command, 0x418, output_address);
        return true;
    }

    *command_size = sizeof(soft_max_width_16_command);
    std::memcpy(command, soft_max_width_16_command, *command_size);
    const uint32_t groups = (width + 7) / 8;
    const uint32_t groups8 = groups * 8;
    const uint32_t half = (width + 1) / 2;
    const uint32_t log2 = ceil_log2(width);
    const uint32_t reciprocal = static_cast<uint32_t>(((UINT64_C(1) << 36) + width / 2) / width);

    put_u32(command, 0x00c, 0x06c00000 | width);
    put_u32(command, 0x018, width << 16);
    put_u32(command, 0x038, width <= 16 ? 0x00000002 : width <= 32 ? 0x00010002 : 0x00030002);
    put_u32(command, 0x040, groups);
    put_u32(command, {0x044, 0x048}, groups8);
    put_u32(command, {0x06c, 0x0e0, 0x1bc, 0x29c, 0x2b0, 0x300, 0x364, 0x368, 0x374}, width);
    put_u32(command, {0x070, 0x080, 0x0e4, 0x1c0, 0x2a0, 0x304}, width * 8);
    put_u32(command, {0x090, 0x0a8, 0x168, 0x238, 0x2c8, 0x388}, (width << 16) | 1);
    put_u32(command, {0x094, 0x0b4, 0x174, 0x220, 0x224, 0x244, 0x250, 0x2d4, 0x384},
            0x00010000 | width);
    put_u32(command, 0x100, ((2 * log2) << 24) | 0x00c00013);
    put_u32(command, 0x104, log2);
    put_u32(command, 0x108, width <= 16 ? 1 : 0);
    put_u32(command, 0x110, reciprocal);
    put_u32(command, {0x128, 0x1a0}, 0x00200000 + groups8);
    put_u32(command, {0x1f8, 0x26c}, 0x00200008 + groups8);
    put_u32(command, {0x1fc, 0x270}, half);
    put_u32(command, {0x200, 0x210, 0x274}, half * 8);
    put_u32(command, 0x2f4, width <= 64 ? 0x00180081 : 0x00180291);
    put_u32(command, 0x31c, width <= 64 ? 0x00021032 : 0x00025210);
    put_u32(command, 0x320, ((2 * log2 + 1) << 24) | 0x0000001a);
    put_u32(command, 0x324, log2);
    put_u32(command, 0x328, width <= 16 ? 1 : 0);
    put_u32(command, 0x330, reciprocal);
    put_u32(command, 0x340, width <= 64 ? 0x197a0804 : 0x087b2904);
    put_u32(command, 0x350, width <= 64 ? 0x000000f4 : 0x000000f6);
    put_u32(command, 0x360, width / 8);
    put_u32(command, 0x03c, input_address);
    put_u32(command, 0x35c, output_address);
    return true;
}

} // namespace

bool op_soft_max(const mtk_soft_max_context * op_context) {
    if (op_context == nullptr || op_context->dma == nullptr || op_context->src == nullptr ||
        op_context->dst == nullptr || op_context->rows == 0 || op_context->width == 0 ||
        op_context->width > 16 || !std::isfinite(op_context->scale)) {
        return false;
    }

    dma_buffer_ptr input(mtk_dma_buffer_alloc(op_context->dma, TENSOR_BUFFER_SIZE, 4096, true));
    dma_buffer_ptr output(mtk_dma_buffer_alloc(op_context->dma, TENSOR_BUFFER_SIZE, 4096, true));
    dma_buffer_ptr mdla_info(mtk_dma_buffer_alloc(op_context->dma, 32, 256, false));
    dma_buffer_ptr mdla_status(mtk_dma_buffer_alloc(op_context->dma, 16, 256, false));
    dma_buffer_ptr exec_info(mtk_dma_buffer_alloc(op_context->dma, 64, 256, false));
    if (!input || !output || !mdla_info || !mdla_status || !exec_info) {
        return false;
    }

    uint8_t command[sizeof(soft_max_width_8_command)];
    size_t command_size;
    if (!build_soft_max_command(
                command,
                &command_size,
                op_context->width,
                mtk_dma_buffer_device_address(input.get()),
                mtk_dma_buffer_device_address(output.get()))) {
        return false;
    }

    dma_buffer_ptr mdla_command(mtk_dma_buffer_alloc(
            op_context->dma, static_cast<uint32_t>(command_size), 256, false));
    if (!mdla_command ||
        !mtk_dma_buffer_write(output.get(), nullptr, 0) ||
        !mtk_dma_buffer_write(mdla_info.get(), nullptr, 0) ||
        !mtk_dma_buffer_write(mdla_command.get(), command, command_size) ||
        !mtk_dma_buffer_write(exec_info.get(), nullptr, 0)) {
        return false;
    }

    const mtk_dma_command_buffer command_buffers[] = {
        {mdla_info.get(), 32, 256, MTK_DMA_INPUT},
        {mdla_status.get(), 16, 256, MTK_DMA_OUTPUT},
        {mdla_command.get(), static_cast<uint32_t>(command_size), 256, MTK_DMA_INPUT},
    };
    std::vector<ggml_fp16_t> fp16_input(op_context->width);
    std::vector<ggml_fp16_t> fp16_output(op_context->width);
    const size_t row_size = static_cast<size_t>(op_context->width) * sizeof(ggml_fp16_t);

    for (uint64_t row = 0; row < op_context->rows; ++row) {
        const float * source = op_context->src + static_cast<size_t>(row) * op_context->width;
        for (uint32_t column = 0; column < op_context->width; ++column) {
            fp16_input[column] = ggml_fp32_to_fp16(source[column] * op_context->scale);
        }
        if (!mtk_dma_buffer_write(input.get(), fp16_input.data(), row_size) ||
            !mtk_dma_buffer_write(mdla_status.get(), nullptr, 0) ||
            !mtk_dma_submit_timeout(
                    op_context->dma,
                    command_buffers,
                    sizeof(command_buffers) / sizeof(command_buffers[0]),
                    exec_info.get(),
                    5000) ||
            !mtk_dma_buffer_read(output.get(), fp16_output.data(), row_size)) {
            return false;
        }
        ggml_fp16_to_fp32_row(
                fp16_output.data(),
                op_context->dst + static_cast<size_t>(row) * op_context->width,
                op_context->width);
    }
    return true;
}
