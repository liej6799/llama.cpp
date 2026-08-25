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

static uint32_t dimension(const char *text) {
    char *end = NULL;
    unsigned long value = strtoul(text, &end, 10);
    if (*text == '\0' || *end != '\0' || value == 0 || value > UINT32_MAX) {
        fprintf(stderr, "invalid dimension: %s\n", text);
        exit(64);
    }
    return (uint32_t)value;
}

int main(int argc, char **argv) {
    if (argc != 6 || (strcmp(argv[1], "float16") != 0 && strcmp(argv[1], "int16") != 0)) {
        fprintf(stderr, "Usage: %s float16|int16 DEVICE M K N\n", argv[0]);
        return 64;
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    bool fp16 = strcmp(argv[1], "float16") == 0;
    bool skip_reference = getenv("MATMUL_SKIP_REFERENCE") != NULL;
    const char *requested_device = argv[2];
    uint32_t m = dimension(argv[3]);
    uint32_t k = dimension(argv[4]);
    uint32_t n = dimension(argv[5]);
    size_t a_count = (size_t)m * k;
    size_t b_count = (size_t)k * n;
    size_t c_count = (size_t)m * n;
    if ((m != 0 && a_count / m != k) || (k != 0 && b_count / k != n) ||
        (m != 0 && c_count / m != n)) {
        fprintf(stderr, "tensor size overflow\n");
        return 64;
    }

    size_t element_size = sizeof(uint16_t);
    void *input = calloc(a_count, element_size);
    void *weights = calloc(b_count, element_size);
    void *bias = calloc(n, fp16 ? sizeof(_Float16) : sizeof(int32_t));
    void *output = calloc(c_count, element_size);
    float *expected = calloc(c_count, sizeof(*expected));
    if (input == NULL || weights == NULL || bias == NULL || output == NULL || expected == NULL) {
        fprintf(stderr, "tensor allocation failed\n");
        return 1;
    }

    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t inner = 0; inner < k; ++inner) {
            int value = (int)((row + inner) % 4) - 1;
            if (fp16) ((_Float16 *)input)[(size_t)row * k + inner] = (_Float16)value;
            else ((int16_t *)input)[(size_t)row * k + inner] = (int16_t)value;
        }
    }
    for (uint32_t column = 0; column < n; ++column) {
        for (uint32_t inner = 0; inner < k; ++inner) {
            int value = (int)((inner + column) % 3) - 1;
            if (fp16) ((_Float16 *)weights)[(size_t)column * k + inner] = (_Float16)value;
            else ((int16_t *)weights)[(size_t)column * k + inner] = (int16_t)value;
        }
    }
    if (!skip_reference) {
        for (uint32_t row = 0; row < m; ++row) {
            for (uint32_t column = 0; column < n; ++column) {
                float sum = 0.0f;
                for (uint32_t inner = 0; inner < k; ++inner) {
                    float av = fp16 ? (float)((_Float16 *)input)[(size_t)row * k + inner]
                                      : (float)((int16_t *)input)[(size_t)row * k + inner];
                    float bv = fp16 ? (float)((_Float16 *)weights)[(size_t)column * k + inner]
                                      : (float)((int16_t *)weights)[(size_t)column * k + inner];
                    sum += av * bv;
                }
                expected[(size_t)row * n + column] = sum;
            }
        }
    }

    const uint32_t input_dims[] = {m, k};
    const uint32_t weight_dims[] = {n, k};
    const uint32_t bias_dims[] = {n};
    const uint32_t output_dims[] = {m, n};
    int32_t tensor_code = fp16 ? ANEURALNETWORKS_TENSOR_FLOAT16
                               : ANEURALNETWORKS_TENSOR_QUANT16_SYMM;
    ANeuralNetworksOperandType input_type = {tensor_code, 2, input_dims,
                                              fp16 ? 0.0f : 1.0f, 0};
    ANeuralNetworksOperandType weight_type = {tensor_code, 2, weight_dims,
                                               fp16 ? 0.0f : 1.0f, 0};
    ANeuralNetworksOperandType output_type = {tensor_code, 2, output_dims,
                                               fp16 ? 0.0f : 1.0f, 0};
    ANeuralNetworksOperandType bias_type = {
        fp16 ? ANEURALNETWORKS_TENSOR_FLOAT16 : ANEURALNETWORKS_TENSOR_INT32,
        1, bias_dims, fp16 ? 0.0f : 1.0f, 0};
    const ANeuralNetworksOperandType scalar_type = {
        ANEURALNETWORKS_INT32, 0, NULL, 0.0f, 0};
    const int32_t activation = ANEURALNETWORKS_FUSED_NONE;

    ANeuralNetworksModel *model = NULL;
    check(ANeuralNetworksModel_create(&model), "create model");
    check(ANeuralNetworksModel_addOperand(model, &input_type), "add input");
    check(ANeuralNetworksModel_addOperand(model, &weight_type), "add weights");
    check(ANeuralNetworksModel_addOperand(model, &bias_type), "add bias");
    check(ANeuralNetworksModel_addOperand(model, &scalar_type), "add activation");
    check(ANeuralNetworksModel_addOperand(model, &output_type), "add output");
    check(ANeuralNetworksModel_setOperandValue(model, 1, weights, b_count * element_size),
          "set weights");
    check(ANeuralNetworksModel_setOperandValue(model, 2, bias,
                                                n * (fp16 ? sizeof(_Float16)
                                                          : sizeof(int32_t))),
          "set bias");
    check(ANeuralNetworksModel_setOperandValue(model, 3, &activation, sizeof(activation)),
          "set activation");
    const uint32_t operation_inputs[] = {0, 1, 2, 3};
    const uint32_t operation_outputs[] = {4};
    int add_status = ANeuralNetworksModel_addOperation(
        model, ANEURALNETWORKS_FULLY_CONNECTED, 4, operation_inputs, 1, operation_outputs);
    printf("%s addOperation status=%d\n", argv[1], add_status);
    if (add_status != ANEURALNETWORKS_NO_ERROR) return 3;
    const uint32_t model_inputs[] = {0};
    const uint32_t model_outputs[] = {4};
    check(ANeuralNetworksModel_identifyInputsAndOutputs(model, 1, model_inputs, 1,
                                                         model_outputs),
          "identify I/O");
    check(ANeuralNetworksModel_finish(model), "finish model");

    uint32_t device_count = 0;
    const ANeuralNetworksDevice *selected = NULL;
    check(ANeuralNetworks_getDeviceCount(&device_count), "get device count");
    for (uint32_t i = 0; i < device_count; ++i) {
        ANeuralNetworksDevice *device = NULL;
        const ANeuralNetworksDevice *candidate = NULL;
        const char *name = NULL;
        bool supported = false;
        check(ANeuralNetworks_getDevice(i, &device), "get device");
        candidate = device;
        check(ANeuralNetworksDevice_getName(device, &name), "get device name");
        check(ANeuralNetworksModel_getSupportedOperationsForDevices(model, &candidate, 1,
                                                                     &supported),
              "query support");
        printf("device=%s supported=%s\n", name, supported ? "yes" : "no");
        if (supported && strcmp(name, requested_device) == 0) selected = device;
    }
    if (selected == NULL) {
        fprintf(stderr, "%s does not support %s fully connected\n", requested_device, argv[1]);
        return 4;
    }

    ANeuralNetworksCompilation *compilation = NULL;
    ANeuralNetworksExecution *execution = NULL;
    ANeuralNetworksEvent *event = NULL;
    check(ANeuralNetworksCompilation_createForDevices(model, &selected, 1, &compilation),
          "create compilation");
    check(ANeuralNetworksCompilation_finish(compilation), "finish compilation");
    check(ANeuralNetworksExecution_create(compilation, &execution), "create execution");
    check(ANeuralNetworksExecution_setInput(execution, 0, NULL, input,
                                             a_count * element_size),
          "set input");
    check(ANeuralNetworksExecution_setOutput(execution, 0, NULL, output,
                                              c_count * element_size),
          "set output");
    check(ANeuralNetworksExecution_startCompute(execution, &event), "start compute");
    check(ANeuralNetworksEvent_wait(event), "wait for result");

    size_t mismatches = 0;
    printf("output:");
    for (size_t i = 0; i < c_count; ++i) {
        float value = fp16 ? (float)((_Float16 *)output)[i] : (float)((int16_t *)output)[i];
        if (!skip_reference && fabsf(value - expected[i]) > (fp16 ? 0.01f : 0.0f)) {
            ++mismatches;
        }
        if (i < 16) printf(" %.3f", value);
    }
    if (skip_reference) printf("; reference skipped\n");
    else printf("; mismatches=%zu\n", mismatches);
    return mismatches == 0 ? 0 : 5;
}
