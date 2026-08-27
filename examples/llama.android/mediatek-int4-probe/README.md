# MediaTek INT4 Weight Probe

This Android application tests TFLite's closest built-in analogue to GGML
`Q4_0`: two `FULLY_CONNECTED` operators with packed signed INT4 weights, F32
activations, and F32 output. It also runs an otherwise equivalent INT8 model as
a control for standard quantized NPU support.

This is not binary-compatible with GGML `Q4_0`. GGML uses an FP16 scale for
each 32-value block and offset-binary nibbles. TFLite uses signed INT4 affine
quantization metadata. A direct GGML `Q4_0` tensor would require a custom
TFLite operator, which the NNAPI delegate cannot submit to an accelerator.

The probe disables XNNPACK and FP16 relaxation, selects each MediaTek NNAPI
device by name, disables NNAPI CPU use, and requires the two-node graph to
collapse to one delegate partition. A correct CPU baseline alone does not
count as NPU support.

Build and install from `examples/llama.android`:

```sh
ANDROID_HOME=/opt/android-sdk ./gradlew :mediatek-int4-probe:assembleDebug
adb install -r mediatek-int4-probe/build/outputs/apk/debug/mediatek-int4-probe-debug.apk
```

The report is shown in the activity and written under the
`MediaTekInt4Probe` logcat tag. `fullyDelegated=true` plus `status=PASS` is the
only positive NPU result.

## Verified result

On an Infinix X6871 (`mt6895`) running Android 15/API 35:

- the TFLite CPU baseline executed both INT4 fully connected operators and
  produced the exact expected value, `0.375`;
- the TFLite NNAPI delegate rejected the INT4 tensor before driver compilation
  for every MediaTek device with `Failed to add NN API tensor: type INT4 is not
  supported`;
- the INT8 control graph fully delegated to both `mtk-mdla_shim` and
  `mtk-neuron_shim`, executed successfully, and produced exactly `0.375`;
- `mtk-gpu_shim` and `mtk-dsp_shim` did not delegate the INT8 control graph.

Therefore this NPU supports standard INT8 quantized fully connected operations
through NNAPI, but GGML `Q4_0` and TFLite INT4 cannot reach it through TFLite
2.16.1's NNAPI delegate. This does not rule out a proprietary MediaTek API with
its own four-bit weight format.

Regenerate the bundled models using the existing probe environment:

```sh
/root/npu-probe/venv/bin/python generate_models.py src/main/assets
```

The execution-plan check uses a package-private API from the pinned TFLite
2.16.1 runtime and must be revisited when changing that dependency.
