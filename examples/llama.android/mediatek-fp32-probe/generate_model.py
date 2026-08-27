#!/usr/bin/env python3
"""Generate the two-node FP32 FULLY_CONNECTED TFLite probe model."""

import argparse
import importlib
import struct

import flatbuffers

ActivationFunctionType = importlib.import_module("tflite.ActivationFunctionType")
Buffer = importlib.import_module("tflite.Buffer")
BuiltinOperator = importlib.import_module("tflite.BuiltinOperator")
BuiltinOptions = importlib.import_module("tflite.BuiltinOptions")
FullyConnectedOptions = importlib.import_module("tflite.FullyConnectedOptions")
Model = importlib.import_module("tflite.Model")
Operator = importlib.import_module("tflite.Operator")
OperatorCode = importlib.import_module("tflite.OperatorCode")
SubGraph = importlib.import_module("tflite.SubGraph")
Tensor = importlib.import_module("tflite.Tensor")
TensorType = importlib.import_module("tflite.TensorType")


WIDTH = 16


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


def make_fc_operator(builder, inputs, output):
    FullyConnectedOptions.Start(builder)
    FullyConnectedOptions.AddFusedActivationFunction(
        builder, ActivationFunctionType.ActivationFunctionType.NONE)
    options = FullyConnectedOptions.End(builder)
    inputs_offset = int_vector(builder, Operator.StartInputsVector, inputs)
    outputs_offset = int_vector(builder, Operator.StartOutputsVector, [output])
    Operator.Start(builder)
    Operator.AddOpcodeIndex(builder, 0)
    Operator.AddInputs(builder, inputs_offset)
    Operator.AddOutputs(builder, outputs_offset)
    Operator.AddBuiltinOptionsType(builder, BuiltinOptions.BuiltinOptions.FullyConnectedOptions)
    Operator.AddBuiltinOptions(builder, options)
    return Operator.End(builder)


def diagonal(value):
    values = [value if row == column else 0.0 for row in range(WIDTH) for column in range(WIDTH)]
    return struct.pack("<%df" % len(values), *values)


def build_model():
    builder = flatbuffers.Builder(8192)
    description = builder.CreateString("MediaTek strict FP32 fully-connected probe")
    subgraph_name = builder.CreateString("main")

    buffer_offsets = [
        make_buffer(builder, b""),
        make_buffer(builder, diagonal(1.0001)),
        make_buffer(builder, struct.pack("<16f", *([0.0] * WIDTH))),
        make_buffer(builder, diagonal(0.75)),
        make_buffer(builder, struct.pack("<16f", *([0.0] * WIDTH))),
    ]
    buffers = offset_vector(builder, Model.StartBuffersVector, buffer_offsets)

    tensor_offsets = [
        make_tensor(builder, "input", [1, WIDTH], 0),
        make_tensor(builder, "weights0", [WIDTH, WIDTH], 1),
        make_tensor(builder, "bias0", [WIDTH], 2),
        make_tensor(builder, "intermediate", [1, WIDTH], 0),
        make_tensor(builder, "weights1", [WIDTH, WIDTH], 3),
        make_tensor(builder, "bias1", [WIDTH], 4),
        make_tensor(builder, "output", [1, WIDTH], 0),
    ]
    tensors = offset_vector(builder, SubGraph.StartTensorsVector, tensor_offsets)
    operators = offset_vector(builder, SubGraph.StartOperatorsVector, [
        make_fc_operator(builder, [0, 1, 2], 3),
        make_fc_operator(builder, [3, 4, 5], 6),
    ])
    inputs = int_vector(builder, SubGraph.StartInputsVector, [0])
    outputs = int_vector(builder, SubGraph.StartOutputsVector, [6])

    SubGraph.Start(builder)
    SubGraph.AddTensors(builder, tensors)
    SubGraph.AddInputs(builder, inputs)
    SubGraph.AddOutputs(builder, outputs)
    SubGraph.AddOperators(builder, operators)
    SubGraph.AddName(builder, subgraph_name)
    subgraph = SubGraph.End(builder)
    subgraphs = offset_vector(builder, Model.StartSubgraphsVector, [subgraph])

    OperatorCode.Start(builder)
    OperatorCode.AddDeprecatedBuiltinCode(builder, BuiltinOperator.BuiltinOperator.FULLY_CONNECTED)
    OperatorCode.AddBuiltinCode(builder, BuiltinOperator.BuiltinOperator.FULLY_CONNECTED)
    OperatorCode.AddVersion(builder, 1)
    operator_code = OperatorCode.End(builder)
    operator_codes = offset_vector(builder, Model.StartOperatorCodesVector, [operator_code])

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
