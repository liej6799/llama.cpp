#include <android/NeuralNetworks.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(int status, const char *operation) {
    if (status != ANEURALNETWORKS_NO_ERROR) {
        fprintf(stderr, "%s failed: NNAPI status %d\n", operation, status);
        exit(1);
    }
}

static void read_exact(const char *path, void *data, size_t size) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        perror(path);
        exit(1);
    }
    if (fread(data, 1, size, file) != size || fgetc(file) != EOF) {
        fprintf(stderr, "%s must contain exactly %zu bytes\n", path, size);
        fclose(file);
        exit(1);
    }
    fclose(file);
}

static void write_exact(const char *path, const void *data, size_t size) {
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        perror(path);
        exit(1);
    }
    if (fwrite(data, 1, size, file) != size || fclose(file) != 0) {
        perror(path);
        exit(1);
    }
}

static uint32_t parse_dimension(const char *text) {
    char *end = NULL;
    unsigned long value = strtoul(text, &end, 10);
    if (*text == '\0' || *end != '\0' || value == 0 || value > UINT32_MAX) {
        fprintf(stderr, "Invalid dimension: %s\n", text);
        exit(64);
    }
    return (uint32_t)value;
}

static float env_scale(const char *name) {
    const char *text = getenv(name);
    if (text == NULL) return 1.0f;
    char *end = NULL;
    float value = strtof(text, &end);
    if (*text == '\0' || *end != '\0' || !isfinite(value) || value <= 0.0f) {
        fprintf(stderr, "Invalid %s: %s\n", name, text);
        exit(64);
    }
    return value;
}

static uint8_t quantize(int64_t value, float multiplier) {
    value = llround((double)value * multiplier) + 128;
    if (value < 0) return 0;
    if (value > 255) return 255;
    return (uint8_t)value;
}

int main(int argc, char **argv) {
    if (argc != 1 && argc != 2 && argc != 5 && argc != 8) {
        fprintf(stderr, "Usage: %s [device [M K N [A.u8 B.u8 C.u8]]]\n", argv[0]);
        return 64;
    }
    setvbuf(stdout, NULL, _IONBF, 0);

    const char *requested_device = argc >= 2 ? argv[1] : NULL;
    uint32_t m = argc >= 5 ? parse_dimension(argv[2]) : 1;
    uint32_t k = argc >= 5 ? parse_dimension(argv[3]) : 3;
    uint32_t n = argc >= 5 ? parse_dimension(argv[4]) : 2;
    uint64_t a_elements64 = (uint64_t)m * k;
    uint64_t b_elements64 = (uint64_t)k * n;
    uint64_t c_elements64 = (uint64_t)m * n;
    if (a_elements64 > SIZE_MAX || b_elements64 > SIZE_MAX || c_elements64 > SIZE_MAX ||
        (uint64_t)n * sizeof(int32_t) > SIZE_MAX) {
        fprintf(stderr, "Tensor sizes exceed the process address space\n");
        return 64;
    }
    size_t a_elements = (size_t)a_elements64;
    size_t b_elements = (size_t)b_elements64;
    size_t c_elements = (size_t)c_elements64;
    unsigned variant = 0;
    const char *variant_text = getenv("MATMUL_VARIANT");
    if (variant_text != NULL) variant = (unsigned)strtoul(variant_text, NULL, 10);
    bool skip_reference = getenv("MATMUL_SKIP_REFERENCE") != NULL;
    const float input_scale = env_scale("MATMUL_INPUT_SCALE");
    const float weight_scale = env_scale("MATMUL_WEIGHT_SCALE");
    const float output_scale = env_scale("MATMUL_OUTPUT_SCALE");
    const float bias_scale = input_scale * weight_scale;
    const float output_multiplier = bias_scale / output_scale;

    uint8_t *input = malloc(a_elements);
    uint8_t *b_matrix = malloc(b_elements);
    uint8_t *weights = malloc(b_elements);
    uint8_t *output = calloc(c_elements, 1);
    uint8_t *expected = malloc(c_elements);
    int32_t *bias = calloc(n, sizeof(*bias));
    if (!input || !b_matrix || !weights || !output || !expected || !bias) {
        fprintf(stderr, "Unable to allocate tensor buffers\n");
        return 1;
    }

    if (argc == 8) {
        read_exact(argv[5], input, a_elements);
        read_exact(argv[6], b_matrix, b_elements);
    } else {
        for (uint32_t row = 0; row < m; ++row) {
            for (uint32_t inner = 0; inner < k; ++inner) {
                unsigned value = (row + inner + (variant == 1 ? 1 : 0)) % 4;
                input[(size_t)row * k + inner] = (uint8_t)(128 + value);
            }
        }
        for (uint32_t inner = 0; inner < k; ++inner) {
            for (uint32_t column = 0; column < n; ++column) {
                unsigned value = variant == 2 ? (inner * 3 + column + 1) % 3
                                              : (inner + column) % 2;
                b_matrix[(size_t)inner * n + column] = (uint8_t)(128 + value);
            }
        }
    }
    const char *dump_a = getenv("MATMUL_DUMP_A");
    const char *dump_b = getenv("MATMUL_DUMP_B");
    if (dump_a != NULL) write_exact(dump_a, input, a_elements);
    if (dump_b != NULL) write_exact(dump_b, b_matrix, b_elements);

    for (uint32_t column = 0; column < n; ++column) {
        for (uint32_t inner = 0; inner < k; ++inner) {
            weights[(size_t)column * k + inner] = b_matrix[(size_t)inner * n + column];
        }
    }
    if (!skip_reference) {
        for (uint32_t row = 0; row < m; ++row) {
            for (uint32_t column = 0; column < n; ++column) {
                int64_t sum = 0;
                for (uint32_t inner = 0; inner < k; ++inner) {
                    sum += ((int32_t)input[(size_t)row * k + inner] - 128) *
                           ((int32_t)b_matrix[(size_t)inner * n + column] - 128);
                }
                expected[(size_t)row * n + column] = quantize(sum, output_multiplier);
            }
        }
    }

    const uint32_t input_dims[] = {m, k};
    const uint32_t weight_dims[] = {n, k};
    const uint32_t bias_dims[] = {n};
    const uint32_t output_dims[] = {m, n};
    const ANeuralNetworksOperandType input_type = {
        ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 2, input_dims, input_scale, 128};
    const ANeuralNetworksOperandType weight_type = {
        ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 2, weight_dims, weight_scale, 128};
    const ANeuralNetworksOperandType bias_type = {
        ANEURALNETWORKS_TENSOR_INT32, 1, bias_dims, bias_scale, 0};
    const ANeuralNetworksOperandType scalar_int = {
        ANEURALNETWORKS_INT32, 0, NULL, 0.0f, 0};
    const ANeuralNetworksOperandType output_type = {
        ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 2, output_dims, output_scale, 128};
    const int32_t activation = ANEURALNETWORKS_FUSED_NONE;

    uint32_t device_count = 0;
    const ANeuralNetworksDevice *accelerators[32];
    uint32_t accelerator_count = 0;
    const ANeuralNetworksDevice *accelerator = NULL;
    check(ANeuralNetworks_getDeviceCount(&device_count), "get device count");
    printf("M=%u K=%u N=%u, A=%zu B=%zu C=%zu bytes\n",
           m, k, n, a_elements, b_elements, c_elements);
    printf("scales: input=%g weight=%g bias=%g output=%g multiplier=%g\n",
           input_scale, weight_scale, bias_scale, output_scale, output_multiplier);
    for (uint32_t i = 0; i < device_count; ++i) {
        ANeuralNetworksDevice *device = NULL;
        const char *name = NULL;
        int32_t type = 0;
        check(ANeuralNetworks_getDevice(i, &device), "get device");
        check(ANeuralNetworksDevice_getName(device, &name), "get device name");
        check(ANeuralNetworksDevice_getType(device, &type), "get device type");
        if ((type == ANEURALNETWORKS_DEVICE_ACCELERATOR || type == ANEURALNETWORKS_DEVICE_GPU) &&
            accelerator_count < 32) {
            accelerators[accelerator_count++] = device;
        }
    }

    ANeuralNetworksModel *model = NULL;
    ANeuralNetworksCompilation *compilation = NULL;
    ANeuralNetworksExecution *execution = NULL;
    ANeuralNetworksEvent *event = NULL;
    check(ANeuralNetworksModel_create(&model), "create model");
    check(ANeuralNetworksModel_addOperand(model, &input_type), "add input");
    check(ANeuralNetworksModel_addOperand(model, &weight_type), "add weights");
    check(ANeuralNetworksModel_addOperand(model, &bias_type), "add bias");
    check(ANeuralNetworksModel_addOperand(model, &scalar_int), "add activation");
    check(ANeuralNetworksModel_addOperand(model, &output_type), "add output");
    check(ANeuralNetworksModel_setOperandValue(model, 1, weights, b_elements), "set weights");
    check(ANeuralNetworksModel_setOperandValue(model, 2, bias, (size_t)n * sizeof(*bias)),
          "set bias");
    check(ANeuralNetworksModel_setOperandValue(model, 3, &activation, sizeof(activation)),
          "set activation");
    const uint32_t operation_inputs[] = {0, 1, 2, 3};
    const uint32_t operation_outputs[] = {4};
    check(ANeuralNetworksModel_addOperation(model, ANEURALNETWORKS_FULLY_CONNECTED, 4,
                                             operation_inputs, 1, operation_outputs),
          "add matrix multiply");
    const uint32_t model_inputs[] = {0};
    const uint32_t model_outputs[] = {4};
    check(ANeuralNetworksModel_identifyInputsAndOutputs(model, 1, model_inputs, 1, model_outputs),
          "identify model I/O");
    check(ANeuralNetworksModel_finish(model), "finish model");

    for (uint32_t i = 0; i < accelerator_count; ++i) {
        bool supported = false;
        check(ANeuralNetworksModel_getSupportedOperationsForDevices(
                  model, &accelerators[i], 1, &supported), "query accelerator support");
        const char *name = NULL;
        check(ANeuralNetworksDevice_getName(accelerators[i], &name), "get candidate name");
        if (supported && (requested_device == NULL || strcmp(requested_device, name) == 0)) {
            accelerator = accelerators[i];
            printf("Selected accelerator: %s\n", name);
            break;
        }
    }
    if (accelerator == NULL) {
        fprintf(stderr, "No requested accelerator supports this matrix multiply\n");
        return 3;
    }

    check(ANeuralNetworksCompilation_createForDevices(model, &accelerator, 1, &compilation),
          "create accelerator compilation");
    check(ANeuralNetworksCompilation_setTimeout(compilation, 30000000000ULL),
          "set compilation timeout");
    check(ANeuralNetworksCompilation_finish(compilation), "finish compilation");
    check(ANeuralNetworksExecution_create(compilation, &execution), "create execution");
    check(ANeuralNetworksExecution_setTimeout(execution, 30000000000ULL), "set execution timeout");
    check(ANeuralNetworksExecution_setInput(execution, 0, NULL, input, a_elements), "set input");
    check(ANeuralNetworksExecution_setOutput(execution, 0, NULL, output, c_elements), "set output");
    check(ANeuralNetworksExecution_startCompute(execution, &event), "start compute");
    check(ANeuralNetworksEvent_wait(event), "wait for result");

    size_t mismatches = 0;
    if (!skip_reference) {
        for (size_t i = 0; i < c_elements; ++i) mismatches += output[i] != expected[i];
    }
    printf("C first values:");
    for (size_t i = 0; i < c_elements && i < 16; ++i) printf(" %u", output[i]);
    if (skip_reference) printf("; reference skipped\n");
    else printf("; mismatches=%zu\n", mismatches);
    if (argc == 8) write_exact(argv[7], output, c_elements);

    ANeuralNetworksEvent_free(event);
    ANeuralNetworksExecution_free(execution);
    ANeuralNetworksCompilation_free(compilation);
    ANeuralNetworksModel_free(model);
    free(input);
    free(b_matrix);
    free(weights);
    free(output);
    free(expected);
    free(bias);
    return mismatches == 0 ? 0 : 4;
}
