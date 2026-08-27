#include <android/NeuralNetworks.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(int status, const char * operation) {
    if (status != ANEURALNETWORKS_NO_ERROR) {
        fprintf(stderr, "%s failed: NNAPI status %d\n", operation, status);
        exit(1);
    }
}

static uint32_t parse_size(const char * text) {
    char * end = NULL;
    unsigned long value = strtoul(text, &end, 10);
    if (*text == '\0' || *end != '\0' || value == 0 || value > UINT32_MAX) {
        fprintf(stderr, "invalid element count: %s\n", text);
        exit(64);
    }
    return (uint32_t) value;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s DEVICE ELEMENTS\n", argv[0]);
        return 64;
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    const char * requested_device = argv[1];
    uint32_t elements = parse_size(argv[2]);
    size_t tensor_size = (size_t) elements * sizeof(_Float16);
    _Float16 * input0 = malloc(tensor_size);
    _Float16 * input1 = malloc(tensor_size);
    _Float16 * output = calloc(elements, sizeof(*output));
    if (input0 == NULL || input1 == NULL || output == NULL) {
        fprintf(stderr, "tensor allocation failed\n");
        return 1;
    }

    static const float pattern0[] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, -3.0f};
    static const float pattern1[] = {0.5f, 1.0f, 1.5f, 2.0f, -0.5f, -1.0f, -1.5f, -2.0f};
    for (uint32_t i = 0; i < elements; ++i) {
        input0[i] = (_Float16) pattern0[i % 8];
        input1[i] = (_Float16) pattern1[i % 8];
    }

    const uint32_t dims[] = {1, elements};
    const ANeuralNetworksOperandType tensor_type = {
        ANEURALNETWORKS_TENSOR_FLOAT16, 2, dims, 0.0f, 0,
    };
    const ANeuralNetworksOperandType scalar_type = {
        ANEURALNETWORKS_INT32, 0, NULL, 0.0f, 0,
    };
    const int32_t activation = ANEURALNETWORKS_FUSED_NONE;
    ANeuralNetworksModel * model = NULL;
    check(ANeuralNetworksModel_create(&model), "create model");
    check(ANeuralNetworksModel_addOperand(model, &tensor_type), "add input 0");
    check(ANeuralNetworksModel_addOperand(model, &tensor_type), "add input 1");
    check(ANeuralNetworksModel_addOperand(model, &scalar_type), "add activation");
    check(ANeuralNetworksModel_addOperand(model, &tensor_type), "add output");
    check(ANeuralNetworksModel_setOperandValue(model, 2, &activation, sizeof(activation)), "set activation");
    const uint32_t operation_inputs[] = {0, 1, 2};
    const uint32_t operation_outputs[] = {3};
    check(ANeuralNetworksModel_addOperation(
              model, ANEURALNETWORKS_ADD, 3, operation_inputs, 1, operation_outputs),
          "add ADD");
    const uint32_t model_inputs[] = {0, 1};
    const uint32_t model_outputs[] = {3};
    check(ANeuralNetworksModel_identifyInputsAndOutputs(model, 2, model_inputs, 1, model_outputs),
          "identify I/O");
    check(ANeuralNetworksModel_finish(model), "finish model");

    uint32_t device_count = 0;
    const ANeuralNetworksDevice * selected = NULL;
    check(ANeuralNetworks_getDeviceCount(&device_count), "get device count");
    for (uint32_t i = 0; i < device_count; ++i) {
        ANeuralNetworksDevice * device = NULL;
        const ANeuralNetworksDevice * candidate = NULL;
        const char * name = NULL;
        bool supported = false;
        check(ANeuralNetworks_getDevice(i, &device), "get device");
        candidate = device;
        check(ANeuralNetworksDevice_getName(device, &name), "get device name");
        check(ANeuralNetworksModel_getSupportedOperationsForDevices(model, &candidate, 1, &supported),
              "query support");
        printf("device=%s supported=%s\n", name, supported ? "yes" : "no");
        if (supported && strcmp(name, requested_device) == 0) {
            selected = device;
        }
    }
    if (selected == NULL) {
        fprintf(stderr, "%s does not support FP16 ADD\n", requested_device);
        return 3;
    }

    ANeuralNetworksCompilation * compilation = NULL;
    ANeuralNetworksExecution * execution = NULL;
    ANeuralNetworksEvent * event = NULL;
    check(ANeuralNetworksCompilation_createForDevices(model, &selected, 1, &compilation),
          "create compilation");
    check(ANeuralNetworksCompilation_finish(compilation), "finish compilation");
    check(ANeuralNetworksExecution_create(compilation, &execution), "create execution");
    check(ANeuralNetworksExecution_setInput(execution, 0, NULL, input0, tensor_size), "set input 0");
    check(ANeuralNetworksExecution_setInput(execution, 1, NULL, input1, tensor_size), "set input 1");
    check(ANeuralNetworksExecution_setOutput(execution, 0, NULL, output, tensor_size), "set output");
    check(ANeuralNetworksExecution_startCompute(execution, &event), "start compute");
    check(ANeuralNetworksEvent_wait(event), "wait for result");

    size_t mismatches = 0;
    printf("output:");
    for (uint32_t i = 0; i < elements; ++i) {
        _Float16 expected = (_Float16) (input0[i] + input1[i]);
        mismatches += memcmp(&output[i], &expected, sizeof(expected)) != 0;
        if (i < 16) {
            printf(" %.3f", (double) output[i]);
        }
    }
    printf("; mismatches=%zu\n", mismatches);
    return mismatches == 0 ? 0 : 4;
}
