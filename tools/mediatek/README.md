# MediaTek examples

`ggml-mediatek-sample` is a focused hardware smoke test for FP16 elementwise
operations and FP16-weight matrix multiplication.

`ggml-mediatek-types` enumerates every `ggml_type` in the current build and
checks `MUL_MAT`, `ADD`, `MUL`, and `SUB`. It executes each valid combination
with MediaTek preferred and the CPU as fallback, then compares the result with
an independently calculated reference. The output uses:

- `MTK:OK` when the operation ran through the MediaTek APUSYS backend;
- `CPU:OK` when the scheduler used the CPU fallback;
- `unsupported` when ggml has no safe kernel for that datatype and operation;
- `n/a` for removed datatype IDs.

Quantized datatypes use an F32 right-hand tensor for elementwise `ADD`, matching
the ggml CPU quantized-add kernel. Quantized `MUL` and `SUB`, and integer
elementwise operations, are reported as unsupported instead of invoking an
invalid CPU kernel. `Q8_1` and `Q8_K` are internal vector-dot formats without a
public general-purpose encoder and are marked `internal`; IQ1/IQ2 formats use
the public importance-matrix quantization path.

## Matrix multiplication

The MediaTek backend accelerates `MUL_MAT` only when its weights are F16.
Quantized weights use the scheduler's CPU fallback. Static model weights are
packed into the MDLA layout once and cached for subsequent graph executions;
temporary tensors continue to use an uncached workspace. The cache is capped at
768 MiB per backend instance; matrices beyond that cap still run correctly but
are repacked through the reusable workspace. Buffers marked with
`GGML_BACKEND_BUFFER_USAGE_WEIGHTS` are treated as immutable for the lifetime of
the backend. Recreate the backend after replacing or modifying such weights.

Up to three adjacent matrix multiplications that share the same input, input
type, row count, and inner dimension are packed side by side and submitted as
one wider MDLA command. Outputs must not alias each other, the input, or any
weight matrix, and their combined width must not exceed 11008. Gemma 3 uses
this path for Q/K/V (`1024 + 256 + 256`) and FFN gate/up (`2048 + 2048`). The
explicit Q/K/V graph ordering keeps all three raw projections live together,
trading some peak compute-buffer usage for fewer backend splits and launches.

For Gemma 3 270M F16 decode, a differential `strace -c` measurement records 72
fence waits and 360 ioctls per additional token. Before same-input batching the
same workload used approximately 131 waits and 716 ioctls per token. Execution
is still synchronous: every fused MDLA command is submitted and fence-waited
before the next command starts.

The shared APUSYS transport can submit multiple independent MDLA subcommands
through one command ioctl and fence; a two-subcommand direct `uint8` matmul
probe is hardware-validated through `tools/mtk-apusys/apusys-matmul`. The ggml
graph path does not use this facility yet. Most remaining decode matmuls are
separated by CPU dependencies, while adjacent same-input Q/K/V and gate/up
operations already use the wider-command fusion described above.

`ggml-mediatek-bench` reports cold packing and steady-state execution time for
the F16 matrix shapes used by Gemma 3 270M. Its weight buffers use the same
immutable-weight cache path as model inference. It also measures the model's
CPU vocabulary-output fallback.

Build with the MediaTek backend enabled, then run:

```sh
./bin/ggml-mediatek-types
./bin/ggml-mediatek-bench
```

To start an interactive Gemma 3 F16 session on the configured Android target:

```sh
./tools/mediatek/run-gemma3-f16.sh
```

Extra arguments are forwarded to `llama-cli`. The `TARGET`, `LLAMA_CLI`,
`MODEL`, `DEVICE`, and `THREADS` environment variables override the defaults.
