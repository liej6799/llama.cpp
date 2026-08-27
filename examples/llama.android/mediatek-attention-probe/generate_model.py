#!/usr/bin/env python3
"""Generate a decomposed scaled dot-product attention TFLite model."""

import argparse
import importlib
import struct

import flatbuffers

ActivationFunctionType = importlib.import_module("tflite.ActivationFunctionType")
BatchMatMulOptions = importlib.import_module("tflite.BatchMatMulOptions")
Buffer = importlib.import_module("tflite.Buffer")
BuiltinOperator = importlib.import_module("tflite.BuiltinOperator")
BuiltinOptions = importlib.import_module("tflite.BuiltinOptions")
Model = importlib.import_module("tflite.Model")
MulOptions = importlib.import_module("tflite.MulOptions")
Operator = importlib.import_module("tflite.Operator")
OperatorCode = importlib.import_module("tflite.OperatorCode")
SoftmaxOptions = importlib.import_module("tflite.SoftmaxOptions")
SubGraph = importlib.import_module("tflite.SubGraph")
Tensor = importlib.import_module("tflite.Tensor")
TensorType = importlib.import_module("tflite.TensorType")


SHAPE = [1, 1, 16, 16]


def int_vector(builder, start, values):
    start(builder, len(values))
    for value in reversed(values):
        builder.PrependInt32(value)
    return builder.EndVector()


def offset_vector(builder, start, values):
    start(builder, len(values))
    for value in reversed(values):
        builder.PrependUOffsetTRelative(value)
    return builder.EndVector()


def make_buffer(builder, data):
    data_offset = builder.CreateByteVector(data) if data else 0
    Buffer.Start(builder)
    if data_offset:
        Buffer.AddData(builder, data_offset)
    return Buffer.End(builder)


def make_tensor(builder, name, shape, buffer_index):
    name_offset = builder.CreateString(name)
    shape_offset = int_vector(builder, Tensor.StartShapeVector, shape)
    Tensor.Start(builder)
    Tensor.AddShape(builder, shape_offset)
    Tensor.AddType(builder, TensorType.TensorType.FLOAT32)
    Tensor.AddBuffer(builder, buffer_index)
    Tensor.AddName(builder, name_offset)
    return Tensor.End(builder)


def make_operator(builder, opcode_index, inputs, output, options_type, options):
    inputs_offset = int_vector(builder, Operator.StartInputsVector, inputs)
    outputs_offset = int_vector(builder, Operator.StartOutputsVector, [output])
    Operator.Start(builder)
    Operator.AddOpcodeIndex(builder, opcode_index)
    Operator.AddInputs(builder, inputs_offset)
    Operator.AddOutputs(builder, outputs_offset)
    Operator.AddBuiltinOptionsType(builder, options_type)
    Operator.AddBuiltinOptions(builder, options)
    return Operator.End(builder)


def make_batch_matmul(builder, inputs, output, adj_y):
    BatchMatMulOptions.Start(builder)
    BatchMatMulOptions.AddAdjX(builder, False)
    BatchMatMulOptions.AddAdjY(builder, adj_y)
    options = BatchMatMulOptions.End(builder)
    return make_operator(
        builder, 0, inputs, output,
        BuiltinOptions.BuiltinOptions.BatchMatMulOptions, options)


def make_mul(builder, inputs, output):
    MulOptions.Start(builder)
    MulOptions.AddFusedActivationFunction(
        builder, ActivationFunctionType.ActivationFunctionType.NONE)
    options = MulOptions.End(builder)
    return make_operator(
        builder, 1, inputs, output,
        BuiltinOptions.BuiltinOptions.MulOptions, options)


def make_softmax(builder, input_tensor, output):
    SoftmaxOptions.Start(builder)
    SoftmaxOptions.AddBeta(builder, 1.0)
    options = SoftmaxOptions.End(builder)
    return make_operator(
        builder, 2, [input_tensor], output,
        BuiltinOptions.BuiltinOptions.SoftmaxOptions, options)


def make_operator_code(builder, builtin, version):
    OperatorCode.Start(builder)
    OperatorCode.AddDeprecatedBuiltinCode(builder, min(builtin, 127))
    OperatorCode.AddBuiltinCode(builder, builtin)
    OperatorCode.AddVersion(builder, version)
    return OperatorCode.End(builder)


def build_model():
    builder = flatbuffers.Builder(8192)
    description = builder.CreateString("MediaTek decomposed scaled dot-product attention probe")
    subgraph_name = builder.CreateString("main")

    buffer_offsets = [
        make_buffer(builder, b""),
        make_buffer(builder, struct.pack("<256f", *([0.25] * 256))),
    ]
    buffers = offset_vector(builder, Model.StartBuffersVector, buffer_offsets)

    tensor_offsets = [
        make_tensor(builder, "query", SHAPE, 0),
        make_tensor(builder, "key", SHAPE, 0),
        make_tensor(builder, "value", SHAPE, 0),
        make_tensor(builder, "scale", SHAPE, 1),
        make_tensor(builder, "scores", SHAPE, 0),
        make_tensor(builder, "scaled_scores", SHAPE, 0),
        make_tensor(builder, "probabilities", SHAPE, 0),
        make_tensor(builder, "output", SHAPE, 0),
    ]
    tensors = offset_vector(builder, SubGraph.StartTensorsVector, tensor_offsets)
    operators = offset_vector(builder, SubGraph.StartOperatorsVector, [
        make_batch_matmul(builder, [0, 1], 4, True),
        make_mul(builder, [4, 3], 5),
        make_softmax(builder, 5, 6),
        make_batch_matmul(builder, [6, 2], 7, False),
    ])
    inputs = int_vector(builder, SubGraph.StartInputsVector, [0, 1, 2])
    outputs = int_vector(builder, SubGraph.StartOutputsVector, [7])

    SubGraph.Start(builder)
    SubGraph.AddTensors(builder, tensors)
    SubGraph.AddInputs(builder, inputs)
    SubGraph.AddOutputs(builder, outputs)
    SubGraph.AddOperators(builder, operators)
    SubGraph.AddName(builder, subgraph_name)
    subgraph = SubGraph.End(builder)
    subgraphs = offset_vector(builder, Model.StartSubgraphsVector, [subgraph])

    operator_codes = offset_vector(builder, Model.StartOperatorCodesVector, [
        make_operator_code(builder, BuiltinOperator.BuiltinOperator.BATCH_MATMUL, 2),
        make_operator_code(builder, BuiltinOperator.BuiltinOperator.MUL, 1),
        make_operator_code(builder, BuiltinOperator.BuiltinOperator.SOFTMAX, 1),
    ])

    Model.Start(builder)
    Model.AddVersion(builder, 3)
    Model.AddOperatorCodes(builder, operator_codes)
    Model.AddSubgraphs(builder, subgraphs)
    Model.AddDescription(builder, description)
    Model.AddBuffers(builder, buffers)
    model = Model.End(builder)
    builder.Finish(model, file_identifier=b"TFL3")
    return bytes(builder.Output())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    args = parser.parse_args()
    with open(args.output, "wb") as output:
        output.write(build_model())


if __name__ == "__main__":
    main()
