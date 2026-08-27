#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mtk_dma_context mtk_dma_context;
typedef struct mtk_dma_buffer mtk_dma_buffer;

typedef enum mtk_dma_direction {
    MTK_DMA_INPUT,
    MTK_DMA_OUTPUT,
} mtk_dma_direction;

typedef struct mtk_dma_command_buffer {
    mtk_dma_buffer * buffer;
    uint32_t size;
    uint32_t alignment;
    mtk_dma_direction direction;
} mtk_dma_command_buffer;

typedef struct mtk_dma_subcommand {
    const mtk_dma_command_buffer * command_buffers;
    size_t n_command_buffers;
} mtk_dma_subcommand;

mtk_dma_context * mtk_dma_init(void);
void mtk_dma_free(mtk_dma_context * ctx);

mtk_dma_buffer * mtk_dma_buffer_alloc(
        mtk_dma_context * ctx, uint32_t size, uint32_t alignment, bool map_device);
void mtk_dma_buffer_free(mtk_dma_buffer * buffer);

bool mtk_dma_buffer_write(mtk_dma_buffer * buffer, const void * data, size_t size);
bool mtk_dma_buffer_read(mtk_dma_buffer * buffer, void * data, size_t size);
bool mtk_dma_buffer_begin_write(mtk_dma_buffer * buffer, void ** data, size_t * size);
bool mtk_dma_buffer_end_write(mtk_dma_buffer * buffer);
size_t mtk_dma_buffer_size(const mtk_dma_buffer * buffer);
uint64_t mtk_dma_buffer_device_address(const mtk_dma_buffer * buffer);

bool mtk_dma_submit(
        mtk_dma_context * ctx,
        const mtk_dma_command_buffer * command_buffers,
        size_t n_command_buffers,
        const mtk_dma_buffer * exec_info);

bool mtk_dma_submit_timeout(
        mtk_dma_context * ctx,
        const mtk_dma_command_buffer * command_buffers,
        size_t n_command_buffers,
        const mtk_dma_buffer * exec_info,
        int timeout_ms);

bool mtk_dma_submit_subcommands_timeout(
        mtk_dma_context * ctx,
        const mtk_dma_subcommand * subcommands,
        size_t n_subcommands,
        // Row-major n_subcommands-by-n_subcommands dependency matrix.
        const uint8_t * adjacency,
        const mtk_dma_buffer * exec_info,
        int timeout_ms);

#ifdef __cplusplus
}
#endif
