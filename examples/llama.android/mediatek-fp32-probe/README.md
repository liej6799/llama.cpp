# MediaTek FP32 Matmul Probe

This Android app tests whether a named MediaTek NNAPI accelerator fully accepts
and executes an FP32 TensorFlow Lite fully-connected graph.

The model has exactly two adjacent FP32 `FULLY_CONNECTED` operators. The app:

- disables XNNPACK;
- tests `mtk-mdla_shim`, `mtk-neuron_shim`, `mtk-gpu_shim`, and
  `mtk-dsp_shim` by exact name;
- disables NNAPI CPU use and FP16 relaxation;
- requires the two-node baseline execution plan to become one NNAPI delegate
  partition before running inference;
- checks an FP32-sensitive expected result.

Build and install from `examples/llama.android`:

```sh
ANDROID_HOME=/opt/android-sdk ./gradlew :mediatek-fp32-probe:assembleDebug
adb install -r mediatek-fp32-probe/build/outputs/apk/debug/mediatek-fp32-probe-debug.apk
```

`status=PASS` means the exact accelerator fully delegated both FP32 operations
and produced the expected FP32-quality output. A successful numerical result
without `fullyDelegated=true` is intentionally not accepted.

The probe runs at launch and writes its report under the
`MediaTekFp32Probe` logcat tag.

## Verified result

On an Infinix X6871 (`mt6895`) running Android 15/API 35, two consecutive runs
produced the same result:

- `mtk-mdla_shim`, `mtk-gpu_shim`, and `mtk-dsp_shim` left both FP32 nodes on
  the CPU (`baselinePlanNodes=2`, `delegatedPlanNodes=2`);
- `mtk-neuron_shim` failed compilation with
  `ANEURALNETWORKS_DEAD_OBJECT` (`nnapiErrno=14`);
- no MediaTek NNAPI accelerator fully delegated the strict FP32 graph.

This demonstrates that the exposed MDLA NNAPI device on this target does not
support this FP32 fully-connected workload. It does not rule out proprietary
interfaces or quantized/FP16 workloads.

The bundled base64 model can be regenerated with the Python `flatbuffers` and
`tflite` schema packages:

```sh
python3 generate_model.py fp32_fc.tflite
base64 fp32_fc.tflite > src/main/assets/fp32_fc.tflite.b64
```

The execution-plan check uses a package-private API from the pinned TFLite
2.16.1 runtime and must be revisited when changing that dependency.
