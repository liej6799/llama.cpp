#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

struct matmul_shape {
    int64_t k;
    int64_t n;
    int64_t m;
    const char * name;
};

bool benchmark(const char * backend_name, const matmul_shape & shape, int runs) {
    ggml_backend_dev_t device = ggml_backend_dev_by_name(backend_name);
    ggml_backend_t backend = device != nullptr ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (backend == nullptr) {
        std::fprintf(stderr, "failed to initialize the %s backend\n", backend_name);
        return false;
    }

    const ggml_init_params weights_params = {
        /* .mem_size   = */ 2 * ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * weights_ctx = ggml_init(weights_params);
    ggml_tensor * weights = ggml_new_tensor_2d(weights_ctx, GGML_TYPE_F16, shape.k, shape.n);
    ggml_backend_buffer_t weights_buffer = ggml_backend_alloc_ctx_tensors(weights_ctx, backend);
    if (weights_buffer != nullptr) {
        ggml_backend_buffer_set_usage(weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    const ggml_init_params compute_params = {
        /* .mem_size   = */ 4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * compute_ctx = ggml_init(compute_params);
    ggml_tensor * input = ggml_new_tensor_2d(compute_ctx, GGML_TYPE_F32, shape.k, shape.m);
    ggml_tensor * output = ggml_mul_mat(compute_ctx, weights, input);
    ggml_backend_buffer_t compute_buffer = ggml_backend_alloc_ctx_tensors(compute_ctx, backend);
    ggml_cgraph * graph = ggml_new_graph_custom(compute_ctx, 16, false);
    ggml_build_forward_expand(graph, output);

    bool ok = weights_buffer != nullptr && compute_buffer != nullptr &&
        ggml_backend_supports_op(backend, output);
    if (ok) {
        std::vector<ggml_fp16_t> weights_data(ggml_nelements(weights), ggml_fp32_to_fp16(0.125f));
        std::vector<float> input_data(ggml_nelements(input), 0.25f);
        ggml_backend_tensor_set(weights, weights_data.data(), 0, ggml_nbytes(weights));
        ggml_backend_tensor_set(input, input_data.data(), 0, ggml_nbytes(input));

        const auto cold_start = std::chrono::steady_clock::now();
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        ggml_backend_synchronize(backend);
        const auto cold_end = std::chrono::steady_clock::now();

        const auto steady_start = std::chrono::steady_clock::now();
        for (int i = 0; ok && i < runs; ++i) {
            ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        }
        ggml_backend_synchronize(backend);
        const auto steady_end = std::chrono::steady_clock::now();

        if (ok) {
            std::vector<float> output_data(ggml_nelements(output));
            ggml_backend_tensor_get(output, output_data.data(), 0, ggml_nbytes(output));
            const float expected = shape.k * 0.125f * 0.25f;
            for (float value : output_data) {
                if (std::fabs(value - expected) > 0.01f) {
                    std::fprintf(stderr, "%s %s produced %.3f, expected %.3f\n",
                        backend_name, shape.name, value, expected);
                    ok = false;
                    break;
                }
            }
        }

        if (ok) {
            const double cold_ms = std::chrono::duration<double, std::milli>(cold_end - cold_start).count();
            const double steady_ms =
                std::chrono::duration<double, std::milli>(steady_end - steady_start).count() / runs;
            const double gflops = 2.0 * shape.m * shape.n * shape.k / (steady_ms * 1.0e6);
            std::printf("%-8s %-18s K=%4lld N=%6lld M=%2lld  cold=%8.3f ms  steady=%7.3f ms  %7.2f GFLOPS\n",
                backend_name,
                shape.name,
                static_cast<long long>(shape.k),
                static_cast<long long>(shape.n),
                static_cast<long long>(shape.m),
                cold_ms,
                steady_ms,
                gflops);
        }
    }

    if (!ok) {
        std::fprintf(stderr, "%s benchmark failed or is unsupported\n", shape.name);
    }
    ggml_backend_buffer_free(compute_buffer);
    ggml_backend_buffer_free(weights_buffer);
    ggml_free(compute_ctx);
    ggml_free(weights_ctx);
    ggml_backend_free(backend);
    return ok;
}

bool benchmark_projection_batch(int runs) {
    constexpr int64_t k = 640;
    constexpr int64_t n = 2048;
    constexpr int64_t m = 1;

    ggml_backend_dev_t device = ggml_backend_dev_by_name("MediaTek");
    ggml_backend_t backend = device != nullptr ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (backend == nullptr) {
        return false;
    }

    const ggml_init_params weights_params = {
        /* .mem_size   = */ 6 * ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * weights_ctx = ggml_init(weights_params);
    ggml_tensor * gate = ggml_new_tensor_2d(weights_ctx, GGML_TYPE_F16, k, n);
    ggml_tensor * up = ggml_new_tensor_2d(weights_ctx, GGML_TYPE_F16, k, n);
    ggml_tensor * extra = ggml_new_tensor_2d(weights_ctx, GGML_TYPE_F16, k, n);
    ggml_backend_buffer_t weights_buffer = ggml_backend_alloc_ctx_tensors(weights_ctx, backend);
    if (weights_buffer != nullptr) {
        ggml_backend_buffer_set_usage(weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    const ggml_init_params compute_params = {
        /* .mem_size   = */ 12 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * compute_ctx = ggml_init(compute_params);
    ggml_tensor * input = ggml_new_tensor_2d(compute_ctx, GGML_TYPE_F32, k, m);
    ggml_tensor * gate_output = ggml_mul_mat(compute_ctx, gate, input);
    ggml_tensor * up_output = ggml_mul_mat(compute_ctx, up, input);
    ggml_tensor * extra_output = ggml_mul_mat(compute_ctx, extra, input);
    ggml_backend_buffer_t compute_buffer = ggml_backend_alloc_ctx_tensors(compute_ctx, backend);
    ggml_cgraph * graph = ggml_new_graph_custom(compute_ctx, 16, false);
    ggml_build_forward_expand(graph, gate_output);
    ggml_build_forward_expand(graph, up_output);
    ggml_build_forward_expand(graph, extra_output);

    bool ok = weights_buffer != nullptr && compute_buffer != nullptr &&
        ggml_backend_supports_op(backend, gate_output) && ggml_backend_supports_op(backend, up_output) &&
        ggml_backend_supports_op(backend, extra_output);
    if (ok) {
        std::vector<ggml_fp16_t> gate_data(ggml_nelements(gate), ggml_fp32_to_fp16(0.125f));
        std::vector<ggml_fp16_t> up_data(ggml_nelements(up), ggml_fp32_to_fp16(-0.0625f));
        std::vector<ggml_fp16_t> extra_data(ggml_nelements(extra), ggml_fp32_to_fp16(0.03125f));
        std::vector<float> input_data(ggml_nelements(input), 0.25f);
        ggml_backend_tensor_set(gate, gate_data.data(), 0, ggml_nbytes(gate));
        ggml_backend_tensor_set(up, up_data.data(), 0, ggml_nbytes(up));
        ggml_backend_tensor_set(extra, extra_data.data(), 0, ggml_nbytes(extra));
        ggml_backend_tensor_set(input, input_data.data(), 0, ggml_nbytes(input));

        const auto cold_start = std::chrono::steady_clock::now();
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        ggml_backend_synchronize(backend);
        const auto cold_end = std::chrono::steady_clock::now();

        const auto steady_start = std::chrono::steady_clock::now();
        for (int i = 0; ok && i < runs; ++i) {
            ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        }
        ggml_backend_synchronize(backend);
        const auto steady_end = std::chrono::steady_clock::now();

        const auto validate = [](ggml_tensor * output, float expected) {
            std::vector<float> data(ggml_nelements(output));
            ggml_backend_tensor_get(output, data.data(), 0, ggml_nbytes(output));
            return std::all_of(data.begin(), data.end(), [expected](float value) {
                return std::fabs(value - expected) <= 0.01f;
            });
        };
        ok = ok && validate(gate_output, k * 0.125f * 0.25f) &&
            validate(up_output, k * -0.0625f * 0.25f) &&
            validate(extra_output, k * 0.03125f * 0.25f);
        if (ok) {
            const double cold_ms = std::chrono::duration<double, std::milli>(cold_end - cold_start).count();
            const double steady_ms =
                std::chrono::duration<double, std::milli>(steady_end - steady_start).count() / runs;
            const double gflops = 2.0 * m * (3 * n) * k / (steady_ms * 1.0e6);
            std::printf("%-8s %-18s K=%4lld N=%6s M=%2lld  cold=%8.3f ms  steady=%7.3f ms  %7.2f GFLOPS\n",
                "MediaTek", "three-output batch", static_cast<long long>(k), "3x2048",
                static_cast<long long>(m), cold_ms, steady_ms, gflops);
        }
    }

    if (!ok) {
        std::fprintf(stderr, "MediaTek three-output batch benchmark failed\n");
    }
    ggml_backend_buffer_free(compute_buffer);
    ggml_backend_buffer_free(weights_buffer);
    ggml_free(compute_ctx);
    ggml_free(weights_ctx);
    ggml_backend_free(backend);
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    int runs = 100;
    if (argc > 1) {
        runs = std::atoi(argv[1]);
        if (runs <= 0) {
            std::fprintf(stderr, "usage: %s [positive run count]\n", argv[0]);
            return 1;
        }
    }

    const std::vector<matmul_shape> shapes = {
        {  640,  1024, 1, "attention Q" },
        {  640,   256, 1, "attention K/V" },
        { 1024,   640, 1, "attention O" },
        {  640,  2048, 1, "FFN gate/up" },
        { 2048,   640, 1, "FFN down" },
        { 2048, 11008, 1, "single-command max" },
        { 2048, 11008, 8, "max, eight rows" },
    };

    bool ok = true;
    for (const matmul_shape & shape : shapes) {
        ok = benchmark("MediaTek", shape, runs) && ok;
    }
    ok = benchmark_projection_batch(runs) && ok;
    ok = benchmark("CPU", { 640, 262144, 1, "vocabulary output" }, std::min(runs, 20)) && ok;
    return ok ? 0 : 1;
}
