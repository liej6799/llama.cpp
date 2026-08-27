#!/usr/bin/env python3
"""Generate INT4-weight and INT8-control fully connected TFLite models."""

import argparse
import base64
import importlib
import pathlib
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
QuantizationParameters = importlib.import_module("tflite.QuantizationParameters")
SubGraph = importlib.import_module("tflite.SubGraph")
Tensor = importlib.import_module("tflite.Tensor")
TensorType = importlib.import_module("tflite.TensorType")


WIDTH = 32


def int_vector(builder, start, values):
    start(builder, len(values))
    for value in reversed(values):
        builder.PrependInt32(value)
    return builder.EndVector()


def float_vector(builder, start, values):
    start(builder, len(values))
    for value in reversed(values):
        builder.PrependFloat32(value)
    return builder.EndVector()


def int64_vector(builder, start, values):
    start(builder, len(values))
    for value in reversed(values):
        builder.PrependInt64(value)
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


def make_quantization(builder, scale, zero_point=0):
    scales = float_vector(builder, QuantizationParameters.StartScaleVector, [scale])
    zero_points = int64_vector(
        builder, QuantizationParameters.StartZeroPointVector, [zero_point])
    QuantizationParameters.Start(builder)
    QuantizationParameters.AddScale(builder, scales)
    QuantizationParameters.AddZeroPoint(builder, zero_points)
    QuantizationParameters.AddQuantizedDimension(builder, 0)
    return QuantizationParameters.End(builder)


def make_tensor(builder, name, shape, tensor_type, buffer_index, quantization=0):
    name_offset = builder.CreateString(name)
    shape_offset = int_vector(builder, Tensor.StartShapeVector, shape)
    Tensor.Start(builder)
    Tensor.AddShape(builder, shape_offset)
    Tensor.AddType(builder, tensor_type)
    Tensor.AddBuffer(builder, buffer_index)
    Tensor.AddName(builder, name_offset)
    if quantization:
        Tensor.AddQuantization(builder, quantization)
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


def diagonal_int(value):
    return [value if row == column else 0 for row in range(WIDTH) for column in range(WIDTH)]


def pack_int4(values):
    if len(values) % 2:
        values.append(0)
    return bytes((values[index] & 0x0F) | ((values[index + 1] & 0x0F) << 4)
                 for index in range(0, len(values), 2))


def build_model(int4):
    builder = flatbuffers.Builder(16384)
    description = builder.CreateString(
        "MediaTek TFLite INT4 weight probe" if int4 else "MediaTek TFLite INT8 control probe")
    subgraph_name = builder.CreateString("main")

    if int4:
        weight_type = TensorType.TensorType.INT4
        weight0 = pack_int4(diagonal_int(4))
        weight1 = pack_int4(diagonal_int(6))
        bias0 = struct.pack("<32f", *([0.0] * WIDTH))
        bias1 = struct.pack("<32f", *([0.0] * WIDTH))
        io_type = TensorType.TensorType.FLOAT32
        bias_type = TensorType.TensorType.FLOAT32
        op_version = 1
    else:
        weight_type = TensorType.TensorType.INT8
        weight0 = struct.pack("<1024b", *diagonal_int(8))
        weight1 = struct.pack("<1024b", *diagonal_int(12))
        bias0 = struct.pack("<32i", *([0] * WIDTH))
        bias1 = struct.pack("<32i", *([0] * WIDTH))
        io_type = TensorType.TensorType.INT8
        bias_type = TensorType.TensorType.INT32
        op_version = 4

    buffer_offsets = [
        make_buffer(builder, b""),
        make_buffer(builder, weight0),
        make_buffer(builder, bias0),
        make_buffer(builder, weight1),
        make_buffer(builder, bias1),
    ]
    buffers = offset_vector(builder, Model.StartBuffersVector, buffer_offsets)

    weight0_quant = make_quantization(builder, 0.125 if int4 else 0.0625)
    weight1_quant = make_quantization(builder, 0.125 if int4 else 0.0625)
    if int4:
        tensor_offsets = [
            make_tensor(builder, "input", [1, WIDTH], io_type, 0),
            make_tensor(builder, "weights0", [WIDTH, WIDTH], weight_type, 1, weight0_quant),
            make_tensor(builder, "bias0", [WIDTH], bias_type, 2),
            make_tensor(builder, "intermediate", [1, WIDTH], io_type, 0),
            make_tensor(builder, "weights1", [WIDTH, WIDTH], weight_type, 3, weight1_quant),
            make_tensor(builder, "bias1", [WIDTH], bias_type, 4),
            make_tensor(builder, "output", [1, WIDTH], io_type, 0),
        ]
    else:
        input_quant = make_quantization(builder, 0.0625)
        bias0_quant = make_quantization(builder, 0.00390625)
        intermediate_quant = make_quantization(builder, 0.0625)
        bias1_quant = make_quantization(builder, 0.00390625)
        output_quant = make_quantization(builder, 0.0625)
        tensor_offsets = [
            make_tensor(builder, "input", [1, WIDTH], io_type, 0, input_quant),
            make_tensor(builder, "weights0", [WIDTH, WIDTH], weight_type, 1, weight0_quant),
            make_tensor(builder, "bias0", [WIDTH], bias_type, 2, bias0_quant),
            make_tensor(builder, "intermediate", [1, WIDTH], io_type, 0, intermediate_quant),
            make_tensor(builder, "weights1", [WIDTH, WIDTH], weight_type, 3, weight1_quant),
            make_tensor(builder, "bias1", [WIDTH], bias_type, 4, bias1_quant),
            make_tensor(builder, "output", [1, WIDTH], io_type, 0, output_quant),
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
    OperatorCode.AddVersion(builder, op_version)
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
    parser.add_argument("output_directory", type=pathlib.Path)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for name, int4 in (("int4_fc", True), ("int8_fc", False)):
        encoded = base64.encodebytes(build_model(int4))
        (args.output_directory / (name + ".tflite.b64")).write_bytes(encoded)


if __name__ == "__main__":
    main()
