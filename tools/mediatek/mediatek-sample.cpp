#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cmath>
#include <cstdio>

int main() {
    ggml_backend_dev_t mediatek_dev = ggml_backend_dev_by_name("MediaTek");
    ggml_backend_dev_t cpu_dev      = ggml_backend_dev_by_name("CPU");
    if (mediatek_dev == nullptr || cpu_dev == nullptr) {
        std::fprintf(stderr, "MediaTek and CPU backends must both be available\n");
        return 1;
    }

    ggml_backend_t mediatek = ggml_backend_dev_init(mediatek_dev, nullptr);
    ggml_backend_t cpu      = ggml_backend_dev_init(cpu_dev, nullptr);
    if (mediatek == nullptr || cpu == nullptr) {
        std::fprintf(stderr, "failed to initialize backends\n");
        if (mediatek != nullptr) {
            ggml_backend_free(mediatek);
        }
        if (cpu != nullptr) {
            ggml_backend_free(cpu);
        }
        return 1;
    }

    ggml_init_params params = {
        /* .mem_size   = */ 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);

    constexpr int64_t n = 8;
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(a);
    ggml_set_input(b);
    ggml_set_name(a, "a");
    ggml_set_name(b, "b");

    ggml_tensor * mul = ggml_mul(ctx, a, b);
    ggml_tensor * add = ggml_add(ctx, mul, a);
    ggml_tensor * sub = ggml_sub(ctx, add, b);
    ggml_set_name(mul, "a * b");
    ggml_set_name(add, "a * b + a");
    ggml_set_name(sub, "a * b + a - b");
    ggml_set_output(sub);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, false);
    ggml_build_forward_expand(graph, sub);

    std::array<ggml_backend_t, 2> backends = { mediatek, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(
        backends.data(), nullptr, backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "failed to allocate graph\n");
    }

    for (ggml_tensor * node : { mul, add, sub }) {
        ggml_backend_t assigned = ggml_backend_sched_get_tensor_backend(sched, node);
        std::printf("%-12s -> %s\n", ggml_op_name(node->op), assigned ? ggml_backend_name(assigned) : "unassigned");
        if (assigned != mediatek) {
            ok = false;
        }
    }

    const std::array<float, n> a_data = { -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
    const std::array<float, n> b_data = {  5.0f,  4.0f, 3.0f, 2.0f, 1.0f, 0.0f, -1.0f, -2.0f };
    const std::array<float, n> expected = { -17.0f, -9.0f, -3.0f, 1.0f, 3.0f, 3.0f, 1.0f, -3.0f };

    if (ok) {
        ggml_backend_tensor_set(a, a_data.data(), 0, sizeof(a_data));
        ggml_backend_tensor_set(b, b_data.data(), 0, sizeof(b_data));

        enum ggml_status status = ggml_backend_sched_graph_compute(sched, graph);
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "graph compute failed: %s\n", ggml_status_to_string(status));
            ok = false;
        }
    }

    std::array<float, n> result = {};
    if (ok) {
        ggml_backend_tensor_get(sub, result.data(), 0, sizeof(result));
        for (size_t i = 0; i < result.size(); ++i) {
            if (std::fabs(result[i] - expected[i]) > 1e-6f) {
                std::fprintf(stderr, "result[%zu] = %.3f, expected %.3f\n", i, result[i], expected[i]);
                ok = false;
            }
        }
    }

    if (ok) {
        std::printf("result:");
        for (float value : result) {
            std::printf(" %.1f", value);
        }
        std::printf("\nMediaTek MUL/ADD/SUB sample passed\n");
    }

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_free(mediatek);
    ggml_backend_free(cpu);

    return ok ? 0 : 1;
}
