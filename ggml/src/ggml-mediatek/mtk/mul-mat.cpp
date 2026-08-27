#include "mtk-ops.h"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t MDLA_MUL_MAT_COMMAND_SIZE = 288;
constexpr size_t PACKED_WEIGHT_CACHE_LIMIT = 768ULL * 1024 * 1024;
constexpr uint32_t MAX_MUL_MAT_OUTPUT_SIZE = 24576;
constexpr size_t MAX_MUL_MAT_BATCH = 3;

struct dma_buffer_deleter {
    void operator()(mtk_dma_buffer * buffer) const {
        mtk_dma_buffer_free(buffer);
    }
};

using dma_buffer_ptr = std::unique_ptr<mtk_dma_buffer, dma_buffer_deleter>;

struct packed_weight_key {
    std::array<const void *, MAX_MUL_MAT_BATCH> data = {};
    std::array<uint32_t, MAX_MUL_MAT_BATCH> n = {};
    uint32_t k;
    uint32_t count;

    bool operator==(const packed_weight_key & other) const {
        return data == other.data && n == other.n && k == other.k && count == other.count;
    }
};

struct packed_weight_key_hash {
    size_t operator()(const packed_weight_key & key) const {
        size_t hash = static_cast<size_t>(key.count);
        hash ^= static_cast<size_t>(key.k) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        for (size_t i = 0; i < key.count; ++i) {
            hash ^= std::hash<const void *>{}(key.data[i]) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            hash ^= static_cast<size_t>(key.n[i]) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        return hash;
    }
};

struct packed_weight_chunk {
    dma_buffer_ptr weights;
    dma_buffer_ptr command;
};

struct packed_weight_entry {
    std::vector<packed_weight_chunk> chunks;
    size_t bytes = 0;
};

} // namespace

struct mtk_mul_mat_workspace {
    explicit mtk_mul_mat_workspace(mtk_dma_context * dma_context) : dma(dma_context) {}

    mtk_dma_context * dma;
    dma_buffer_ptr weights;
    dma_buffer_ptr input;
    dma_buffer_ptr output;
    dma_buffer_ptr mdla_info;
    dma_buffer_ptr mdla_status;
    dma_buffer_ptr mdla_command;
    dma_buffer_ptr exec_info;
    bool metadata_initialized = false;
    std::vector<ggml_fp16_t> fp16_input;
    std::vector<ggml_fp16_t> fp16_output;
    std::vector<float> partial_output;
    std::unordered_map<packed_weight_key, packed_weight_entry, packed_weight_key_hash> packed_weights;
    size_t packed_weight_bytes = 0;
};

namespace {

bool align_up(uint64_t value, uint32_t alignment, uint32_t * result) {
    const uint64_t aligned = (value + alignment - 1) / alignment * alignment;
    if (aligned > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    *result = static_cast<uint32_t>(aligned);
    return true;
}

bool ranges_overlap(const void * first, size_t first_size, const void * second, size_t second_size) {
    const uintptr_t first_begin = reinterpret_cast<uintptr_t>(first);
    const uintptr_t second_begin = reinterpret_cast<uintptr_t>(second);
    if (first_size == 0 || second_size == 0) {
        return false;
    }
    return first_begin < second_begin ? second_begin - first_begin < first_size :
                                        first_begin - second_begin < second_size;
}

void put_u32(uint8_t * data, size_t offset, uint32_t value) {
    std::memcpy(data + offset, &value, sizeof(value));
}

bool encode_dva(uint64_t dva, uint32_t * encoded) {
    if ((dva & 0xf) != 0 || (dva >> 4) > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    *encoded = static_cast<uint32_t>(dva >> 4);
    return true;
}

bool build_mul_mat_command(
        uint8_t * command,
        uint32_t k,
        uint32_t n,
        uint32_t header_size,
        uint64_t weights_dva,
        uint64_t input_dva,
        uint64_t output_dva) {
    uint32_t weights_address;
    uint32_t input_address;
    uint32_t output_address;
    uint32_t tile_size;
    if (command == nullptr || k < 16 || k > 2048 || k % 16 != 0 ||
        n < 16 || n > 11008 || n % 16 != 0 ||
        !encode_dva(weights_dva, &weights_address) ||
        !encode_dva(input_dva, &input_address) ||
        !encode_dva(output_dva, &output_address) ||
        !align_up(static_cast<uint64_t>(k) * 32, 4096, &tile_size)) {
        return false;
    }

    uint32_t tile_a = 0x230e3005 + (k << 15);
    uint32_t tile_b = 0x0030e300 + (k << 11);
    if (k >= 488 && k <= 992) {
        tile_size = 0x00304300;
        tile_a = 0x230e6005 + (k << 17);
        tile_b = 0x0030e600 + (k << 13);
    }

    std::memset(command, 0, MDLA_MUL_MAT_COMMAND_SIZE);
    put_u32(command, 0x000, 0xa500000a);
    put_u32(command, 0x004, 0x00010001);
    put_u32(command, 0x008, 0x00010001);
    put_u32(command, 0x00c, 0x06c00000 | n);
    put_u32(command, 0x014, 0x00010001);
    put_u32(command, 0x018, n > 512 ? 0x02000200 : 0x02000000);
    put_u32(command, 0x020, 0x00010001);
    put_u32(command, 0x024, 0x00010000);
    put_u32(command, 0x028, 0x0000012f);
    put_u32(command, 0x02c, 0xa5001118);
    put_u32(command, 0x030, 0x08000151);
    put_u32(command, 0x034, 0x00800222);
    put_u32(command, 0x044, k);
    put_u32(command, 0x048, 0x08000000 | tile_size);
    put_u32(command, 0x04c, k);
    put_u32(command, 0x050, tile_a);
    put_u32(command, 0x054, weights_address);
    put_u32(command, 0x058, (k / 2) * (header_size / 256));
    put_u32(command, 0x05c, k / 2);
    put_u32(command, 0x060, 0x03000000 | k);
    put_u32(command, 0x064, 0x00010000 | n);
    put_u32(command, 0x070, 0x00000002);
    put_u32(command, 0x078, input_address);
    put_u32(command, 0x07c, k);
    put_u32(command, 0x080, k);
    put_u32(command, 0x084, k);
    put_u32(command, 0x090, 0xa5002213);
    put_u32(command, 0x094, 0x01184001);
    put_u32(command, 0x098, 0x0000006c);
    put_u32(command, 0x09c, 0x00000021);
    put_u32(command, 0x0a0, 0x00000002);
    put_u32(command, 0x0ac, n << 16);
    put_u32(command, 0x0b0, tile_size);
    put_u32(command, 0x0b4, tile_b);
    put_u32(command, 0x0b8, k);
    put_u32(command, 0x0bc, k);
    put_u32(command, 0x0c8, 0x00000100);
    put_u32(command, 0x0d0, 0x00000023);
    put_u32(command, 0x0d8, 0x000004f0);
    put_u32(command, 0x0e0, 0xa500348d);
    put_u32(command, 0x0e4, 0x000020c1);
    put_u32(command, 0x0e8, 0x000000f0);
    put_u32(command, 0x0ec, UINT32_MAX);
    put_u32(command, 0x0f0, UINT32_MAX);
    put_u32(command, 0x0f4, output_address);
    put_u32(command, 0x0f8, n / 8);
    put_u32(command, 0x0fc, n);
    put_u32(command, 0x100, n);
    put_u32(command, 0x104, 0x0000000f);
    put_u32(command, 0x108, UINT32_MAX);
    put_u32(command, 0x10c, n);
    put_u32(command, 0x110, UINT32_MAX);
    put_u32(command, 0x114, UINT32_MAX);
    return true;
}

bool packed_size(uint32_t k, uint32_t header_size, uint32_t * result) {
    return align_up(static_cast<uint64_t>(k / 2) * header_size, 4096, result);
}

bool ensure_buffer(
        dma_buffer_ptr & buffer,
        mtk_dma_context * dma,
        uint32_t size,
        uint32_t alignment,
        bool map_device) {
    if (buffer != nullptr && mtk_dma_buffer_size(buffer.get()) >= size) {
        return true;
    }
    dma_buffer_ptr replacement(mtk_dma_buffer_alloc(dma, size, alignment, map_device));
    if (replacement == nullptr) {
        return false;
    }
    buffer = std::move(replacement);
    return true;
}

bool pack_weights(
        mtk_dma_buffer * packed,
        const mtk_mul_mat_context * op_contexts,
        size_t count,
        uint32_t source_offset,
        uint32_t k,
        uint32_t total_n,
        uint32_t header_size) {
    if (packed == nullptr || op_contexts == nullptr || count == 0 || count > MAX_MUL_MAT_BATCH) {
        return false;
    }

    void * mapped_data;
    size_t mapped_size;
    if (!mtk_dma_buffer_begin_write(packed, &mapped_data, &mapped_size)) {
        return false;
    }

    std::memset(mapped_data, 0, mapped_size);
    auto * output = static_cast<uint16_t *>(mapped_data);
    const uint32_t k_groups = k / 2;
    const uint32_t channel_tiles = header_size / 64;
    const uint32_t channel_super_stride = header_size / 256;
    uint32_t destination_column = 0;
    for (size_t matrix = 0; matrix < count; ++matrix) {
        const auto * weights = static_cast<const uint16_t *>(op_contexts[matrix].weights);
        if (weights == nullptr) {
            mtk_dma_buffer_end_write(packed);
            return false;
        }
        for (uint32_t source_column = 0; source_column < op_contexts[matrix].n;
             ++source_column, ++destination_column) {
            const uint32_t column_group = destination_column / 4;
            const uint32_t channel_tile = column_group / 4;
            const uint32_t permuted_tile =
                (channel_tile % 4) * channel_super_stride + channel_tile / 4;
            const size_t reordered_group =
                static_cast<size_t>(column_group % 4) * channel_tiles + permuted_tile;
            for (uint32_t inner = 0; inner < k; ++inner) {
                const size_t tile = reordered_group * k_groups + inner / 2;
                const size_t destination = tile * 8 + (destination_column % 4) * 2 + inner % 2;
                if ((destination + 1) * sizeof(uint16_t) > mapped_size) {
                    mtk_dma_buffer_end_write(packed);
                    return false;
                }
                output[destination] =
                    weights[static_cast<size_t>(source_column) * op_contexts[matrix].k + source_offset + inner];
            }
        }
    }
    if (destination_column != total_n) {
        mtk_dma_buffer_end_write(packed);
        return false;
    }
    return mtk_dma_buffer_end_write(packed);
}

packed_weight_entry * get_packed_weights(
        mtk_mul_mat_workspace * workspace,
        const mtk_mul_mat_context * op_contexts,
        size_t count,
        uint32_t total_n,
        uint32_t header_size) {
    packed_weight_key key = {};
    key.k = op_contexts[0].k;
    key.count = static_cast<uint32_t>(count);
    for (size_t i = 0; i < count; ++i) {
        if (!op_contexts[i].cache_weights) {
            return nullptr;
        }
        key.data[i] = op_contexts[i].weights;
        key.n[i] = op_contexts[i].n;
    }

    auto found = workspace->packed_weights.find(key);
    if (found != workspace->packed_weights.end()) {
        return &found->second;
    }

    packed_weight_entry entry;
    for (uint32_t k_offset = 0; k_offset < op_contexts[0].k; k_offset += 2048) {
        const uint32_t chunk_k = std::min<uint32_t>(2048, op_contexts[0].k - k_offset);
        uint32_t chunk_size;
        if (!packed_size(chunk_k, header_size, &chunk_size) ||
            entry.bytes > PACKED_WEIGHT_CACHE_LIMIT - chunk_size ||
            workspace->packed_weight_bytes > PACKED_WEIGHT_CACHE_LIMIT - entry.bytes - chunk_size) {
            return nullptr;
        }
        dma_buffer_ptr chunk(mtk_dma_buffer_alloc(workspace->dma, chunk_size, 4096, true));
        if (chunk == nullptr || !pack_weights(
                chunk.get(),
                op_contexts,
                count,
                k_offset,
                chunk_k,
                total_n,
                header_size)) {
            return nullptr;
        }
        dma_buffer_ptr command(mtk_dma_buffer_alloc(
            workspace->dma, MDLA_MUL_MAT_COMMAND_SIZE, 256, false));
        uint8_t command_data[MDLA_MUL_MAT_COMMAND_SIZE];
        if (command == nullptr || !build_mul_mat_command(
                command_data,
                chunk_k,
                total_n,
                header_size,
                mtk_dma_buffer_device_address(chunk.get()),
                mtk_dma_buffer_device_address(workspace->input.get()),
                mtk_dma_buffer_device_address(workspace->output.get())) ||
            !mtk_dma_buffer_write(command.get(), command_data, sizeof(command_data))) {
            return nullptr;
        }
        entry.bytes += chunk_size;
        entry.chunks.push_back({std::move(chunk), std::move(command)});
    }

    workspace->packed_weight_bytes += entry.bytes;
    auto inserted = workspace->packed_weights.emplace(key, std::move(entry));
    return &inserted.first->second;
}

bool prepare_workspace(
        mtk_mul_mat_workspace * workspace,
        uint32_t max_chunk_k,
        uint32_t n,
        uint32_t input_size) {
    if (!ensure_buffer(workspace->input, workspace->dma, input_size, 4096, true) ||
        !ensure_buffer(workspace->output, workspace->dma, MAX_MUL_MAT_OUTPUT_SIZE, 4096, true) ||
        !ensure_buffer(workspace->mdla_info, workspace->dma, 32, 256, false) ||
        !ensure_buffer(workspace->mdla_status, workspace->dma, 16, 256, false) ||
        !ensure_buffer(workspace->mdla_command, workspace->dma, MDLA_MUL_MAT_COMMAND_SIZE, 256, false) ||
        !ensure_buffer(workspace->exec_info, workspace->dma, 64, 256, false)) {
        return false;
    }
    if (!workspace->metadata_initialized) {
        if (!mtk_dma_buffer_write(workspace->mdla_info.get(), nullptr, 0) ||
            !mtk_dma_buffer_write(workspace->mdla_status.get(), nullptr, 0) ||
            !mtk_dma_buffer_write(workspace->exec_info.get(), nullptr, 0)) {
            return false;
        }
        workspace->metadata_initialized = true;
    }
    workspace->fp16_input.resize(max_chunk_k);
    workspace->fp16_output.resize(n);
    workspace->partial_output.resize(n);
    return true;
}

} // namespace

mtk_mul_mat_workspace * mtk_mul_mat_workspace_create(mtk_dma_context * dma) {
    return dma != nullptr ? new (std::nothrow) mtk_mul_mat_workspace(dma) : nullptr;
}

void mtk_mul_mat_workspace_free(mtk_mul_mat_workspace * workspace) {
    delete workspace;
}

bool op_mul_mat(const mtk_mul_mat_context * op_context) {
    return op_mul_mat_batch(op_context, 1);
}

bool op_mul_mat_batch(const mtk_mul_mat_context * op_contexts, size_t count) {
    if (op_contexts == nullptr || count == 0 || count > MAX_MUL_MAT_BATCH) {
        return false;
    }

    const mtk_mul_mat_context & first = op_contexts[0];
    uint64_t total_n_u64 = 0;
    for (size_t i = 0; i < count; ++i) {
        const mtk_mul_mat_context & current = op_contexts[i];
        if (current.dma == nullptr || current.workspace == nullptr || current.workspace->dma != current.dma ||
            current.dma != first.dma || current.workspace != first.workspace || current.weights == nullptr ||
            current.input == nullptr || current.input != first.input || current.input_f32 != first.input_f32 ||
            current.output == nullptr || current.m == 0 || current.m != first.m ||
            current.k < 16 || current.k > 4096 || current.k % 16 != 0 || current.k != first.k ||
            current.n < 16 || current.n > 11008 || current.n % 16 != 0) {
            return false;
        }
        total_n_u64 += current.n;
    }
    if (total_n_u64 > 11008) {
        return false;
    }

    const size_t input_element_size = first.input_f32 ? sizeof(float) : sizeof(uint16_t);
    const size_t input_size = static_cast<size_t>(first.m) * first.k * input_element_size;
    for (size_t i = 0; i < count; ++i) {
        const size_t output_size = static_cast<size_t>(op_contexts[i].m) * op_contexts[i].n * sizeof(float);
        for (size_t j = 0; j < count; ++j) {
            const size_t weights_size = static_cast<size_t>(op_contexts[j].k) * op_contexts[j].n * sizeof(uint16_t);
            const size_t other_output_size =
                static_cast<size_t>(op_contexts[j].m) * op_contexts[j].n * sizeof(float);
            if (ranges_overlap(op_contexts[i].output, output_size, op_contexts[j].weights, weights_size) ||
                ranges_overlap(op_contexts[i].output, output_size, op_contexts[j].input, input_size) ||
                (i != j && ranges_overlap(
                    op_contexts[i].output, output_size, op_contexts[j].output, other_output_size))) {
                return false;
            }
        }
    }
    const uint32_t total_n = static_cast<uint32_t>(total_n_u64);

    uint32_t header_size;
    uint32_t dma_input_size;
    const uint32_t max_chunk_k = std::min<uint32_t>(2048, first.k);
    if (!align_up(static_cast<uint64_t>(total_n) * 4, 256, &header_size) ||
        !align_up(static_cast<uint64_t>(max_chunk_k) * sizeof(uint16_t), 4096, &dma_input_size) ||
        !prepare_workspace(first.workspace, max_chunk_k, total_n, dma_input_size)) {
        return false;
    }

    mtk_mul_mat_workspace * workspace = first.workspace;
    packed_weight_entry * cached_weights =
        get_packed_weights(workspace, op_contexts, count, total_n, header_size);
    const size_t output_row_size = static_cast<size_t>(total_n) * sizeof(uint16_t);

    size_t chunk_index = 0;
    for (uint32_t k_offset = 0; k_offset < first.k; k_offset += 2048, ++chunk_index) {
        const uint32_t chunk_k = std::min<uint32_t>(2048, first.k - k_offset);
        mtk_dma_buffer * packed;
        mtk_dma_buffer * command_buffer;
        if (cached_weights != nullptr) {
            packed = cached_weights->chunks[chunk_index].weights.get();
            command_buffer = cached_weights->chunks[chunk_index].command.get();
        } else {
            uint32_t chunk_size;
            if (!packed_size(chunk_k, header_size, &chunk_size) ||
                !ensure_buffer(workspace->weights, workspace->dma, chunk_size, 4096, true) ||
                !pack_weights(
                    workspace->weights.get(),
                    op_contexts,
                    count,
                    k_offset,
                    chunk_k,
                    total_n,
                    header_size)) {
                return false;
            }
            packed = workspace->weights.get();
            uint8_t command[MDLA_MUL_MAT_COMMAND_SIZE];
            if (!build_mul_mat_command(
                    command,
                    chunk_k,
                    total_n,
                    header_size,
                    mtk_dma_buffer_device_address(packed),
                    mtk_dma_buffer_device_address(workspace->input.get()),
                    mtk_dma_buffer_device_address(workspace->output.get())) ||
                !mtk_dma_buffer_write(workspace->mdla_command.get(), command, sizeof(command))) {
                return false;
            }
            command_buffer = workspace->mdla_command.get();
        }

        const mtk_dma_command_buffer command_buffers[] = {
            {workspace->mdla_info.get(), 32, 256, MTK_DMA_INPUT},
            {workspace->mdla_status.get(), 16, 256, MTK_DMA_OUTPUT},
            {command_buffer, MDLA_MUL_MAT_COMMAND_SIZE, 256, MTK_DMA_INPUT},
        };

        const size_t input_row_size = static_cast<size_t>(chunk_k) * sizeof(uint16_t);
        for (uint32_t row = 0; row < first.m; ++row) {
            const uint16_t * input_row;
            if (first.input_f32) {
                const auto * source = static_cast<const float *>(first.input) +
                    static_cast<size_t>(row) * first.k + k_offset;
                ggml_fp32_to_fp16_row(source, workspace->fp16_input.data(), chunk_k);
                input_row = workspace->fp16_input.data();
            } else {
                input_row = static_cast<const uint16_t *>(first.input) +
                    static_cast<size_t>(row) * first.k + k_offset;
            }
            if (!mtk_dma_buffer_write(workspace->input.get(), input_row, input_row_size) ||
                !mtk_dma_submit_timeout(
                    first.dma,
                    command_buffers,
                    sizeof(command_buffers) / sizeof(command_buffers[0]),
                    workspace->exec_info.get(),
                    30000) ||
                !mtk_dma_buffer_read(workspace->output.get(), workspace->fp16_output.data(), output_row_size)) {
                return false;
            }

            uint32_t output_offset = 0;
            for (size_t matrix = 0; matrix < count; ++matrix) {
                const mtk_mul_mat_context & current = op_contexts[matrix];
                float * output_row = current.output + static_cast<size_t>(row) * current.n;
                if (k_offset == 0) {
                    ggml_fp16_to_fp32_row(
                        workspace->fp16_output.data() + output_offset, output_row, current.n);
                } else {
                    ggml_fp16_to_fp32_row(
                        workspace->fp16_output.data() + output_offset,
                        workspace->partial_output.data() + output_offset,
                        current.n);
                    for (uint32_t column = 0; column < current.n; ++column) {
                        output_row[column] += workspace->partial_output[output_offset + column];
                    }
                }
                output_offset += current.n;
            }
        }
    }
    return true;
}
