#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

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
        /* .mem_size   = */ 24 * ggml_tensor_overhead() + ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);

    constexpr int64_t n = 8;
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n);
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

    constexpr int64_t mat_k = 4096;
    constexpr int64_t mat_n = 1024;
    constexpr int64_t mat_m = 2;
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, mat_k, mat_n);
    ggml_tensor * input   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mat_k, mat_m);
    ggml_tensor * matmul  = ggml_mul_mat(ctx, weights, input);
    ggml_set_input(weights);
    ggml_set_input(input);
    ggml_set_name(weights, "weights");
    ggml_set_name(input, "input");
    ggml_set_name(matmul, "weights * input");
    ggml_set_output(matmul);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, false);
    ggml_build_forward_expand(graph, sub);
    ggml_build_forward_expand(graph, matmul);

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
    ggml_backend_t matmul_backend = ggml_backend_sched_get_tensor_backend(sched, matmul);
    std::printf("%-12s -> %s\n", ggml_op_name(matmul->op),
                matmul_backend ? ggml_backend_name(matmul_backend) : "unassigned");
    if (matmul_backend != mediatek) {
        ok = false;
    }

    const std::array<float, n> a_values = { -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
    const std::array<float, n> b_values = {  5.0f,  4.0f, 3.0f, 2.0f, 1.0f, 0.0f, -1.0f, -2.0f };
    const std::array<float, n> expected = { -17.0f, -9.0f, -3.0f, 1.0f, 3.0f, 3.0f, 1.0f, -3.0f };
    std::array<ggml_fp16_t, n> a_data;
    std::array<ggml_fp16_t, n> b_data;
    ggml_fp32_to_fp16_row(a_values.data(), a_data.data(), n);
    ggml_fp32_to_fp16_row(b_values.data(), b_data.data(), n);

    std::vector<ggml_fp16_t> weights_data(mat_k * mat_n);
    std::vector<float> input_data(mat_k * mat_m);
    std::vector<float> expected_matmul(mat_n * mat_m);
    uint32_t random_state = 0x12345678;
    const auto random_value = [&random_state]() {
        random_state = random_state * 1664525u + 1013904223u;
        return (static_cast<int32_t>(random_state >> 16) - 32768) / 131072.0f;
    };
    for (int64_t column = 0; column < mat_n; ++column) {
        for (int64_t inner = 0; inner < mat_k; ++inner) {
            weights_data[column * mat_k + inner] = ggml_fp32_to_fp16(random_value());
        }
    }
    for (int64_t row = 0; row < mat_m; ++row) {
        for (int64_t inner = 0; inner < mat_k; ++inner) {
            input_data[row * mat_k + inner] = random_value();
        }
        for (int64_t column = 0; column < mat_n; ++column) {
            float sum = 0.0f;
            for (int64_t inner = 0; inner < mat_k; ++inner) {
                sum += input_data[row * mat_k + inner] *
                       ggml_fp16_to_fp32(weights_data[column * mat_k + inner]);
            }
            expected_matmul[row * mat_n + column] = sum;
        }
    }

    if (ok) {
        ggml_backend_tensor_set(a, a_data.data(), 0, sizeof(a_data));
        ggml_backend_tensor_set(b, b_data.data(), 0, sizeof(b_data));
        ggml_backend_tensor_set(weights, weights_data.data(), 0, weights_data.size() * sizeof(weights_data[0]));
        ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(input_data[0]));

        enum ggml_status status = ggml_backend_sched_graph_compute(sched, graph);
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "graph compute failed: %s\n", ggml_status_to_string(status));
            ok = false;
        }
    }

    std::array<ggml_fp16_t, n> result = {};
    std::vector<float> matmul_result(mat_n * mat_m);
    if (ok) {
        ggml_backend_tensor_get(sub, result.data(), 0, sizeof(result));
        for (size_t i = 0; i < result.size(); ++i) {
            const float value = ggml_fp16_to_fp32(result[i]);
            if (std::fabs(value - expected[i]) > 1e-3f) {
                std::fprintf(stderr, "result[%zu] = %.3f, expected %.3f\n", i, value, expected[i]);
                ok = false;
            }
        }
        ggml_backend_tensor_get(
            matmul, matmul_result.data(), 0, matmul_result.size() * sizeof(matmul_result[0]));
        for (size_t i = 0; i < matmul_result.size(); ++i) {
            if (std::fabs(matmul_result[i] - expected_matmul[i]) > 0.01f) {
                std::fprintf(stderr, "matmul[%zu] = %.3f, expected %.3f\n",
                             i, matmul_result[i], expected_matmul[i]);
                ok = false;
                break;
            }
        }
    }

    if (ok) {
        std::printf("result:");
        for (ggml_fp16_t value : result) {
            std::printf(" %.1f", ggml_fp16_to_fp32(value));
        }
        std::printf("\nMediaTek MUL/ADD/SUB and FP16 MUL_MAT sample passed\n");
    }

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_free(mediatek);
    ggml_backend_free(cpu);

    return ok ? 0 : 1;
}
