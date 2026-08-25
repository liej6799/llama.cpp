# Direct APUSYS Matmul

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

The backend generates the 320-byte MDLA command stream and APUSYS metadata at
runtime. It transposes and tiles `B`, pads `K/N` to multiples of 16 using the
zero point, executes one row at a time, and crops the output back to `[M,N]`.
No per-shape command templates are needed.

The generated command is capture-tested for padded `K <= 4096` and
`N <= 11008`. The complete `M=512,K=4096,N=11008` operation completed in
4.457 seconds on the test device.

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
`apusys_probe` prints the direct middleware ABI capabilities, while
`apusys_replay` retains the original fixed-shape replay used during bring-up.

## 16-bit experiments

`mtk-mdla_shim` supports FP16 fully connected operations, but rejected `K=3555`
and larger in the `N=16` limit probe. The requested `K=4096,N=11008` shape is
also rejected and therefore needs two `K=2048` passes and an accumulation. A
vendor FP16 run at `M=512,K=2048,N=11008`
completed in 6.448 seconds. Its captured APUSYS stream uses one MDLA subcommand,
a 288-byte command, and no EDMA stage. The direct backend does not yet implement
the distinct FP16 weight packing or two-pass accumulation; the capture harness
can reproduce that stream for future work.

NNAPI does not define 16-bit quantized tensors for `FULLY_CONNECTED`. A signed
`TENSOR_QUANT16_SYMM` model is rejected by `ANeuralNetworksModel_addOperation`
with `ANEURALNETWORKS_BAD_DATA` before it reaches the MediaTek driver.
