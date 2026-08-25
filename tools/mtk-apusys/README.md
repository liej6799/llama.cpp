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

The backend transposes and tiles `B` into MDLA's packed format. It reuses an
`M=1` command template for every row, so `M` is runtime-configurable. `K` must
currently be a multiple of 16, and the selected `K/N` pair must have a matching
template under `/tmp/apusys-templates/k${K}n${N}`. Templates for `16/16` and
`4096/11008` are included in `templates/` and should be deployed to that path.

Use `--template DIR` to select a template elsewhere. The directory must contain
`shape.txt`, `mdla-command.bin`, `command.bin`, and `subcommands.bin`.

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
the distinct FP16 weight packing or two-pass accumulation. The captured
half-depth stream is retained in `templates/fp16-k2048n11008` for that work.

NNAPI does not define 16-bit quantized tensors for `FULLY_CONNECTED`. A signed
`TENSOR_QUANT16_SYMM` model is rejected by `ANeuralNetworksModel_addOperation`
with `ANEURALNETWORKS_BAD_DATA` before it reaches the MediaTek driver.
