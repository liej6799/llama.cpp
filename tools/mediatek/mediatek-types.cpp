#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

enum class operation {
    mul_mat,
    add,
    mul,
    sub,
};

struct run_result {
    std::string text;
    bool executed;
    bool failed;
};

bool is_plain_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
            return true;
        default:
            return false;
    }
}

bool has_public_quantizer(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

bool can_encode(ggml_type type) {
    if (is_plain_type(type)) {
        return true;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    return has_public_quantizer(type) && traits->to_float != nullptr;
}

template<typename T>
void encode_integers(const std::vector<float> & values, std::vector<uint8_t> & encoded) {
    auto * output = reinterpret_cast<T *>(encoded.data());
    for (size_t i = 0; i < values.size(); ++i) {
        output[i] = static_cast<T>(std::llround(values[i] * 8.0f));
    }
}

bool encode_values(
        ggml_type type,
        const std::vector<float> & values,
        int64_t n_per_row,
        int64_t n_rows,
        std::vector<uint8_t> & encoded) {
    if (static_cast<int64_t>(values.size()) != n_per_row * n_rows) {
        return false;
    }

    encoded.assign(ggml_row_size(type, n_per_row) * n_rows, 0);
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(encoded.data(), values.data(), encoded.size());
            return true;
        case GGML_TYPE_F16:
            ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t *>(encoded.data()), values.size());
            return true;
        case GGML_TYPE_BF16:
            ggml_fp32_to_bf16_row(values.data(), reinterpret_cast<ggml_bf16_t *>(encoded.data()), values.size());
            return true;
        case GGML_TYPE_I8:
            encode_integers<int8_t>(values, encoded);
            return true;
        case GGML_TYPE_I16:
            encode_integers<int16_t>(values, encoded);
            return true;
        case GGML_TYPE_I32:
            encode_integers<int32_t>(values, encoded);
            return true;
        case GGML_TYPE_I64:
            encode_integers<int64_t>(values, encoded);
            return true;
        case GGML_TYPE_F64: {
            auto * output = reinterpret_cast<double *>(encoded.data());
            for (size_t i = 0; i < values.size(); ++i) {
                output[i] = values[i];
            }
            return true;
        }
        default:
            break;
    }

    if (!can_encode(type)) {
        return false;
    }
    std::vector<float> imatrix(values.size(), 1.0f);
    const size_t written = ggml_quantize_chunk(
        type, values.data(), encoded.data(), 0, n_rows, n_per_row, imatrix.data());
    return written == encoded.size();
}

template<typename T>
void decode_integers(const std::vector<uint8_t> & encoded, std::vector<float> & values) {
    const auto * input = reinterpret_cast<const T *>(encoded.data());
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(input[i]);
    }
}

bool decode_values(
        ggml_type type,
        const std::vector<uint8_t> & encoded,
        int64_t n_per_row,
        int64_t n_rows,
        std::vector<float> & values) {
    values.resize(static_cast<size_t>(n_per_row) * n_rows);
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(values.data(), encoded.data(), encoded.size());
            return true;
        case GGML_TYPE_F16:
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(encoded.data()), values.data(), values.size());
            return true;
        case GGML_TYPE_BF16:
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(encoded.data()), values.data(), values.size());
            return true;
        case GGML_TYPE_I8:
            decode_integers<int8_t>(encoded, values);
            return true;
        case GGML_TYPE_I16:
            decode_integers<int16_t>(encoded, values);
            return true;
        case GGML_TYPE_I32:
            decode_integers<int32_t>(encoded, values);
            return true;
        case GGML_TYPE_I64:
            decode_integers<int64_t>(encoded, values);
            return true;
        case GGML_TYPE_F64: {
            const auto * input = reinterpret_cast<const double *>(encoded.data());
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = static_cast<float>(input[i]);
            }
            return true;
        }
        default:
            break;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (traits->to_float == nullptr) {
        return false;
    }
    const size_t row_size = ggml_row_size(type, n_per_row);
    for (int64_t row = 0; row < n_rows; ++row) {
        traits->to_float(encoded.data() + row * row_size, values.data() + row * n_per_row, n_per_row);
    }
    return true;
}

bool cpu_kernel_is_safe(ggml_type type, operation op) {
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    const ggml_type_traits_cpu * cpu_traits = ggml_get_type_traits_cpu(type);
    if (op == operation::mul_mat) {
        return can_encode(type) && (type == GGML_TYPE_F32 || traits->to_float != nullptr) &&
               (type == GGML_TYPE_F32 || (cpu_traits->vec_dot != nullptr && cpu_traits->nrows > 0));
    }
    if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        return true;
    }
    return op == operation::add && ggml_is_quantized(type) && can_encode(type) &&
           cpu_traits->from_float != nullptr;
}

ggml_tensor * make_operation(
        ggml_context * ctx,
        ggml_type type,
        operation op,
        ggml_tensor ** src0,
        ggml_tensor ** src1) {
    constexpr int64_t n = 256;
    if (op == operation::mul_mat) {
        const int64_t k = type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 ? 2080 : n;
        *src0 = ggml_new_tensor_2d(ctx, type, k, 16);
        *src1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 2);
        return ggml_mul_mat(ctx, *src0, *src1);
    }

    *src0 = ggml_new_tensor_1d(ctx, type, n);
    const ggml_type rhs_type = op == operation::add && ggml_is_quantized(type) ? GGML_TYPE_F32 : type;
    *src1 = ggml_new_tensor_1d(ctx, rhs_type, n);
    switch (op) {
        case operation::add: return ggml_add(ctx, *src0, *src1);
        case operation::mul: return ggml_mul(ctx, *src0, *src1);
        case operation::sub: return ggml_sub(ctx, *src0, *src1);
        case operation::mul_mat: break;
    }
    return nullptr;
}

bool verify_result(
        ggml_type type,
        operation op,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * output,
        const std::vector<uint8_t> & src0_encoded,
        const std::vector<uint8_t> & src1_encoded,
        const std::vector<float> & output_values,
        float * max_error) {
    std::vector<float> src0_values;
    std::vector<float> src1_values;
    if (!decode_values(src0->type, src0_encoded, src0->ne[0], ggml_nrows(src0), src0_values) ||
        !decode_values(src1->type, src1_encoded, src1->ne[0], ggml_nrows(src1), src1_values)) {
        return false;
    }

    std::vector<float> expected(output_values.size());
    if (op == operation::mul_mat) {
        const int64_t k = src0->ne[0];
        const int64_t n = src0->ne[1];
        const int64_t m = src1->ne[1];
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t column = 0; column < n; ++column) {
                float sum = 0.0f;
                for (int64_t i = 0; i < k; ++i) {
                    sum += src0_values[column * k + i] * src1_values[row * k + i];
                }
                expected[row * n + column] = sum;
            }
        }
    } else {
        for (size_t i = 0; i < expected.size(); ++i) {
            switch (op) {
                case operation::add: expected[i] = src0_values[i] + src1_values[i]; break;
                case operation::mul: expected[i] = src0_values[i] * src1_values[i]; break;
                case operation::sub: expected[i] = src0_values[i] - src1_values[i]; break;
                case operation::mul_mat: break;
            }
        }

        // Elementwise kernels store back to the source datatype, including requantization.
        if (output->type != GGML_TYPE_F32) {
            std::vector<uint8_t> expected_encoded;
            std::vector<float> expected_decoded;
            if (ggml_is_quantized(output->type)) {
                const ggml_from_float_t from_float = ggml_get_type_traits_cpu(output->type)->from_float;
                if (from_float == nullptr) {
                    return false;
                }
                const size_t row_size = ggml_row_size(output->type, output->ne[0]);
                expected_encoded.assign(row_size * ggml_nrows(output), 0);
                for (int64_t row = 0; row < ggml_nrows(output); ++row) {
                    from_float(expected.data() + row * output->ne[0],
                               expected_encoded.data() + row * row_size, output->ne[0]);
                }
            } else if (!encode_values(
                           output->type, expected, output->ne[0], ggml_nrows(output), expected_encoded)) {
                return false;
            }
            if (!decode_values(
                    output->type, expected_encoded, output->ne[0], ggml_nrows(output), expected_decoded)) {
                return false;
            }
            expected = std::move(expected_decoded);
        }
    }

    *max_error = 0.0f;
    float max_expected = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(output_values[i])) {
            return false;
        }
        *max_error = std::max(*max_error, std::abs(output_values[i] - expected[i]));
        max_expected = std::max(max_expected, std::abs(expected[i]));
    }

    const bool quantized = ggml_is_quantized(type);
    const float tolerance = quantized ? 0.10f + 0.05f * max_expected
                          : type == GGML_TYPE_F16 ? 0.01f + 0.01f * max_expected
                          : type == GGML_TYPE_BF16 ? 0.02f + 0.02f * max_expected
                          : 0.0005f + 0.0005f * max_expected;
    return *max_error <= tolerance;
}

run_result run_operation(
        ggml_type type,
        operation op,
        ggml_backend_t mediatek,
        ggml_backend_t cpu) {
    ggml_init_params params = {
        /* .mem_size   = */ 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return {"CTX-FAIL", false, true};
    }

    ggml_tensor * src0;
    ggml_tensor * src1;
    ggml_tensor * output = make_operation(ctx, type, op, &src0, &src1);
    ggml_set_input(src0);
    ggml_set_input(src1);
    ggml_set_output(output);

    const bool mediatek_support = ggml_backend_supports_op(mediatek, output);
    const bool cpu_support = ggml_backend_supports_op(cpu, output) && cpu_kernel_is_safe(type, op);
    if (!mediatek_support && !cpu_support) {
        ggml_free(ctx);
        return {"unsupported", false, false};
    }

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);
    std::array<ggml_backend_t, 2> backends = {mediatek, cpu};
    ggml_backend_sched_t scheduler = ggml_backend_sched_new(
        backends.data(), nullptr, backends.size(), 16, false, true);
    if (!ggml_backend_sched_alloc_graph(scheduler, graph)) {
        ggml_backend_sched_free(scheduler);
        ggml_free(ctx);
        return {"ALLOC-FAIL", false, true};
    }

    std::vector<float> src0_values(ggml_nelements(src0));
    std::vector<float> src1_values(ggml_nelements(src1));
    for (size_t i = 0; i < src0_values.size(); ++i) {
        src0_values[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 16.0f;
    }
    for (size_t i = 0; i < src1_values.size(); ++i) {
        src1_values[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 16.0f;
    }

    std::vector<uint8_t> src0_encoded;
    std::vector<uint8_t> src1_encoded;
    bool initialized = encode_values(src0->type, src0_values, src0->ne[0], ggml_nrows(src0), src0_encoded) &&
                       encode_values(src1->type, src1_values, src1->ne[0], ggml_nrows(src1), src1_encoded);
    if (!initialized) {
        ggml_backend_sched_free(scheduler);
        ggml_free(ctx);
        return {"INIT-FAIL", false, true};
    }
    ggml_backend_tensor_set(src0, src0_encoded.data(), 0, src0_encoded.size());
    ggml_backend_tensor_set(src1, src1_encoded.data(), 0, src1_encoded.size());

    ggml_backend_t assigned = ggml_backend_sched_get_tensor_backend(scheduler, output);
    const ggml_status status = ggml_backend_sched_graph_compute(scheduler, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_sched_free(scheduler);
        ggml_free(ctx);
        return {"EXEC-FAIL", true, true};
    }

    std::vector<uint8_t> output_encoded(ggml_nbytes(output));
    std::vector<float> output_values;
    ggml_backend_tensor_get(output, output_encoded.data(), 0, output_encoded.size());
    const bool decoded = decode_values(
        output->type, output_encoded, output->ne[0], ggml_nrows(output), output_values);
    float max_error = 0.0f;
    const bool verified = decoded && verify_result(
        type, op, src0, src1, output, src0_encoded, src1_encoded, output_values, &max_error);

    std::string backend_name = assigned == mediatek ? "MTK" : assigned == cpu ? "CPU" : "?";
    if (!verified) {
        std::fprintf(stderr, "%s %s validation failed (max error %.6g)\n",
                     ggml_type_name(type), ggml_op_name(output->op), max_error);
    }
    ggml_backend_sched_free(scheduler);
    ggml_free(ctx);
    return {backend_name + (verified ? ":OK" : ":BAD"), true, !verified};
}

std::string storage_description(ggml_type type) {
    if (ggml_blck_size(type) == 0 || ggml_type_size(type) == 0) {
        return "removed";
    }
    if (!can_encode(type)) {
        return "internal";
    }
    return ggml_is_quantized(type) ? "quantized" : "plain";
}

} // namespace

int main() {
    ggml_backend_dev_t mediatek_device = ggml_backend_dev_by_name("MediaTek");
    ggml_backend_dev_t cpu_device = ggml_backend_dev_by_name("CPU");
    if (mediatek_device == nullptr || cpu_device == nullptr) {
        std::fprintf(stderr, "MediaTek and CPU backends must both be available\n");
        return 1;
    }

    ggml_backend_t mediatek = ggml_backend_dev_init(mediatek_device, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_device, nullptr);
    if (mediatek == nullptr || cpu == nullptr) {
        std::fprintf(stderr, "failed to initialize MediaTek or CPU backend\n");
        if (mediatek != nullptr) {
            ggml_backend_free(mediatek);
        }
        if (cpu != nullptr) {
            ggml_backend_free(cpu);
        }
        return 1;
    }

    std::printf("Every ggml type is checked. Execution uses MediaTek first and safe CPU fallback.\n");
    std::printf("Quantized elementwise tests use quantized + F32 for ADD; MUL/SUB are unsupported by ggml CPU.\n\n");
    std::printf(" ID %-28s %-10s %5s %5s  %-11s %-11s %-11s %-11s\n",
                "TYPE", "STORAGE", "BLOCK", "BYTES", "MUL_MAT", "ADD", "MUL", "SUB");

    int executed = 0;
    int failures = 0;
    for (int id = 0; id < GGML_TYPE_COUNT; ++id) {
        const ggml_type type = static_cast<ggml_type>(id);
        const int64_t block_size = ggml_blck_size(type);
        const size_t type_size = ggml_type_size(type);
        const std::string storage = storage_description(type);
        if (block_size == 0 || type_size == 0) {
            std::printf("%3d %-28.28s %-10s %5lld %5zu  %-11s %-11s %-11s %-11s\n",
                        id, ggml_type_name(type), storage.c_str(), static_cast<long long>(block_size), type_size,
                        "n/a", "n/a", "n/a", "n/a");
            continue;
        }

        std::array<run_result, 4> results = {
            run_operation(type, operation::mul_mat, mediatek, cpu),
            run_operation(type, operation::add, mediatek, cpu),
            run_operation(type, operation::mul, mediatek, cpu),
            run_operation(type, operation::sub, mediatek, cpu),
        };
        for (const run_result & result : results) {
            executed += result.executed ? 1 : 0;
            failures += result.failed ? 1 : 0;
        }
        std::printf("%3d %-28.28s %-10s %5lld %5zu  %-11s %-11s %-11s %-11s\n",
                    id, ggml_type_name(type), storage.c_str(), static_cast<long long>(block_size), type_size,
                    results[0].text.c_str(), results[1].text.c_str(),
                    results[2].text.c_str(), results[3].text.c_str());
    }

    std::printf("\nexecuted=%d failures=%d\n", executed, failures);
    ggml_quantize_free();
    ggml_backend_free(mediatek);
    ggml_backend_free(cpu);
    return failures == 0 ? 0 : 1;
}
