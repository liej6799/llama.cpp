# MediaTek Attention Probe

This Android app tests a decomposed scaled dot-product attention graph on the
MediaTek MDLA NNAPI device. The FP32 TFLite graph is:

```text
BATCH_MATMUL(Q, K, adj_y=true)
MUL(scores, 0.25)
SOFTMAX(beta=1)
BATCH_MATMUL(probabilities, V)
```

All tensors have static shape `[1,1,16,16]`. The NNAPI delegate is restricted
to `mtk-mdla_shim`, NNAPI CPU use and XNNPACK are disabled, and FP16 relaxation
is enabled. A passing result requires the four-node CPU execution plan to
become one delegate node and to match a Java FP32 reference within FP16
tolerance.

Generate the model and build the app from `examples/llama.android`:

```sh
python3 mediatek-attention-probe/generate_model.py attention.tflite
base64 attention.tflite > mediatek-attention-probe/src/main/assets/attention.tflite.b64
ANDROID_HOME=/opt/android-sdk ./gradlew :mediatek-attention-probe:assembleDebug
```

The app runs at launch and writes its result under the
`MediaTekAttentionProbe` logcat tag. Full delegation proves that the named
NNAPI device accepted the complete decomposed attention graph. APUSYS ioctl
capture is required to establish whether the vendor compiler fused it into a
single hardware Flash Attention command.

## Verified Result

On the Infinix X6871 (`mt6895`) running Android 15/API 35:

- the CPU execution plan contained all four TFLite nodes;
- `mtk-mdla_shim` accepted two of the four nodes as one delegate partition;
- the resulting execution plan contained three nodes, so the graph was not
  fully delegated;
- delegate construction and invocation both returned NNAPI error code zero;
- the mixed CPU/NPU output matched the FP32 reference with maximum error
  `0.00014084578`;
- APUSYS capture observed command ioctl `0xc0604122` with three subcommands:
  EDMA, MDLA, and EDMA. The MDLA command buffer was 608 bytes.

This proves that part of the decomposed attention graph executes on MDLA, but
the complete SDPA pattern is not accepted as an end-to-end NPU partition and
there is no evidence that it becomes a fused Flash Attention kernel.
