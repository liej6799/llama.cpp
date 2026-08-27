# Direct APUSYS Tools

## FP16 elementwise ADD

`apusys-add16` executes a standalone two-input, one-output FP16 operation:

```text
output[i] = input0[i] + input1[i]
```

The input and output files contain raw little-endian IEEE 754 binary16 values
and must contain exactly two bytes per element. Lengths from 1 through 1024 are
supported.

```sh
./apusys-add16 \
  --elements 1024 \
  --input0 INPUT0.f16 \
  --input1 INPUT1.f16 \
  --output OUTPUT.f16
```

`neuron_add16` and `capture_add16.sh` provide the vendor NNAPI validation and
capture path used to derive the direct command.

Both direct executors share the backend's `mtk-dma` transport for APUSYS buffer
allocation, mapping, synchronization, submission, fence handling, and cleanup.
Their operation-specific MDLA command generation remains separate.

## Quantized matmul

`apusys-matmul` executes asymmetric `uint8` fully connected operations directly
through `/dev/apusys`, without NNAPI or the MediaTek Neuron userspace SDK.

Matrices use scale `1.0`, zero point `128`, and conventional row-major layout:

- `A`: `[M,K]`
- `B`: `[K,N]`
- `C`: `[M,N]`

Example:

```sh
./apusys-matmul \
  --m 512 --k 4096 --n 11008 \
  --a A.u8 --b B.u8 --c C.u8
```

An arbitrary positive requantization multiplier can be supplied with
`--multiplier`. For NNAPI affine tensors it is:

```text
multiplier = input_scale * weight_scale / output_scale
```

For example, `--multiplier 0.75` was hardware-verified against the vendor
NNAPI implementation.

The backend generates the 320-byte MDLA command stream and APUSYS metadata at
runtime. It transposes and tiles `B`, pads `K/N` to multiples of 16 using the
zero point, executes one row at a time, and crops the output back to `[M,N]`.
No per-shape command templates are needed.

The generated command is capture-tested for padded `K <= 4096` and
`N <= 11008`. The complete `M=512,K=4096,N=11008` operation completed in
4.457 seconds on the test device.

### Multiple subcommands

`--queue-two` submits two independent MDLA matmuls in one APUSYS command and
waits on one fence per input row. The subcommands share immutable packed
weights and input buffers, use separate command, status, and output buffers,
and have a zero `2 x 2` adjacency matrix:

```sh
./apusys-matmul --queue-two \
  --m 2 --k 16 --n 16 \
  --a A.u8 --b B.u8 --c C.u8
```

The tool compares both outputs byte-for-byte before writing `C.u8`. This path
was hardware-verified at `M=2,K=16,N=16` against the normal direct result and
at the maximum generated-command shape `M=1,K=4096,N=11008`. A syscall trace
of the two-row case showed two fence waits for four matmuls, plus setup and
buffer-management ioctls.

The shared `mtk-dma` transport accepts up to 64 subcommands, 16 command buffers
per subcommand, and a caller-provided row-major adjacency matrix. Execution
metadata requires 48 bytes per subcommand. The existing single-subcommand API
uses the same implementation with a one-element zero adjacency matrix.

## Command generation

The dimension fields, tile strides, and mode transitions were derived from 48
independent vendor command captures. Important boundaries are:

- The output ramp saturates at `N=1024`.
- Large-output mode starts at `N=2064`.
- The special reduction encoding applies for `K=976..1984`.
- Packed weights use 4x4 tiles with 64-channel padding and a four-way channel
  tile permutation.

Generated streams matched every aligned capture byte-for-byte. Unseen aligned,
unaligned, mode-boundary, and target-sized outputs were also checked against the
vendor NNAPI implementation.

Scale captures show that MDLA only consumes the combined requantization ratio,
not the three scales independently. The 320-byte stream encodes it as:

```text
power    = floor(log2(multiplier))
fraction = round((multiplier / 2^power) * 2^30)
word[0xF4] = 0x20000000 | ((0x7E8 - 0x20 * power) & 0x7FF)
word[0xFC] = fraction
```

Power-of-two and non-power-of-two captures were used to derive both fields.
Captures with the same ratio but different input, weight, and output scales
produced identical non-address command fields.

This native quantized command still returns a requantized `uint8` tensor. It
does not expose the raw INT32 accumulator used by the Rockchip-style W8A8
scheme. The MediaTek GGML backend optionally uses it for `Q8_0` by applying
per-column weight scales after the NPU result and adaptively selecting the
shared requantization multiplier from a conservative pass. This avoids FP16
conversion but remains approximate and opt-in. `Q4_0` and `Q4_K` continue to
use the FP16 MDLA command.

## Build

Configure this directory with the Android NDK toolchain:

```sh
cmake -S tools/mtk-apusys -B build-mtk-apusys \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-30
cmake --build build-mtk-apusys -j
```

The `neuron_matmul` programs are vendor NNAPI validation and capture harnesses.
`apusys_capture` traces APUSYS ioctls from the MediaTek NNAPI shim service.
`neuron_matmul` accepts `MATMUL_INPUT_SCALE`, `MATMUL_WEIGHT_SCALE`, and
`MATMUL_OUTPUT_SCALE` for requantization captures.
`apusys_probe` prints the direct middleware ABI capabilities, while
`apusys_replay` retains the original fixed-shape replay used during bring-up.

## 16-bit experiments

`mtk-mdla_shim` supports FP16 fully connected operations, but rejected `K=3555`
and larger in the `N=16` limit probe. The requested `K=4096,N=11008` shape is
also rejected as one command. The MediaTek ggml backend executes it as two
`K=2048` passes and accumulates their FP16 partial outputs into the required F32
ggml result. A vendor FP16 run at `M=512,K=2048,N=11008`
completed in 6.448 seconds. Its captured APUSYS stream uses one MDLA subcommand,
a 288-byte command, and no EDMA stage. The direct backend implements the
distinct FP16 weight packing for contiguous 2D `GGML_OP_MUL_MAT` with F16
weights, F16 or F32 inputs, K and N divisible by 16, `K<=4096`, and
`N<=11008`.

Multi-subcommand submission has so far been validated with the direct
asymmetric `uint8` command above. Multiple FP16 MDLA subcommands and non-zero
dependency matrices have not yet been hardware-tested.

NNAPI does not define 16-bit quantized tensors for `FULLY_CONNECTED`. A signed
`TENSOR_QUANT16_SYMM` model is rejected by `ANeuralNetworksModel_addOperation`
with `ANEURALNETWORKS_BAD_DATA` before it reaches the MediaTek driver.
