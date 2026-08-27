package com.example.mediatekint4probe;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.util.Base64;
import android.util.Log;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.tensorflow.lite.ExecutionPlanInspector;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.nnapi.NnApiDelegate;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

public final class MainActivity extends Activity {
    private static final String[] ACCELERATORS = {
            "mtk-mdla_shim",
            "mtk-neuron_shim",
            "mtk-gpu_shim",
            "mtk-dsp_shim",
    };
    private static final int WIDTH = 32;
    private static final float EXPECTED = 0.375f;

    private TextView output;
    private Button runButton;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(32, 32, 32, 32);
        content.setBackgroundColor(Color.rgb(250, 244, 235));

        TextView title = new TextView(this);
        title.setText("MediaTek INT4 Weight Probe");
        title.setTextSize(22);
        title.setTextColor(Color.rgb(65, 32, 18));
        title.setGravity(Gravity.CENTER_HORIZONTAL);
        content.addView(title, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        runButton = new Button(this);
        runButton.setText("Run INT4 and INT8 tests");
        runButton.setOnClickListener(view -> runProbe());
        content.addView(runButton, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        output = new TextView(this);
        output.setText("INT4 is the closest TFLite analogue to GGML Q4_0; INT8 is the NPU control.\n");
        output.setTextSize(14);
        output.setTextColor(Color.rgb(48, 35, 28));
        content.addView(output, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        ScrollView scroll = new ScrollView(this);
        scroll.addView(content);
        setContentView(scroll);
        runProbe();
    }

    private void runProbe() {
        runButton.setEnabled(false);
        output.setText("Running...\n");
        new Thread(() -> {
            String report;
            try {
                long delayMs = getIntent().getLongExtra("probeDelayMs", 0);
                if (delayMs > 0) {
                    Thread.sleep(delayMs);
                }
                report = probeModel("int4_fc.tflite.b64", true)
                        + "\n" + probeModel("int8_fc.tflite.b64", false);
            } catch (Throwable error) {
                report = "status=APP_ERROR\n" + error.getClass().getSimpleName()
                        + ": " + error.getMessage();
            }
            String finalReport = report;
            Log.i("MediaTekInt4Probe", finalReport.replace('\n', ' '));
            runOnUiThread(() -> {
                output.setText(finalReport);
                runButton.setEnabled(true);
            });
        }, "int4-probe").start();
    }

    private String probeModel(String asset, boolean int4) throws IOException {
        byte[] model = loadModel(asset);
        StringBuilder report = new StringBuilder();
        report.append("model=").append(int4
                ? "2x FC FLOAT32_IO+INT4_WEIGHTS\n"
                : "2x FC INT8_IO+INT8_WEIGHTS\n");

        int baselinePlanNodes;
        float baselineValue;
        Interpreter.Options baselineOptions = new Interpreter.Options().setUseXNNPACK(false);
        try (Interpreter baseline = new Interpreter(modelBuffer(model), baselineOptions)) {
            baselinePlanNodes = ExecutionPlanInspector.length(baseline);
            baselineValue = runInference(baseline, int4);
        }
        float baselineError = Math.abs(baselineValue - EXPECTED);
        report.append("baselinePlanNodes=").append(baselinePlanNodes).append('\n');
        report.append(String.format(Locale.US, "baselineValue=%.6f baselineError=%.6g\n",
                baselineValue, baselineError));
        if (baselinePlanNodes != 2 || baselineError > 0.001f) {
            return report.append("status=INVALID_CPU_BASELINE\n").toString();
        }

        for (String accelerator : ACCELERATORS) {
            report.append(probeAccelerator(model, accelerator, int4)).append('\n');
        }
        return report.toString();
    }

    private String probeAccelerator(byte[] model, String accelerator, boolean int4) {
        StringBuilder report = new StringBuilder("accelerator=").append(accelerator).append('\n');
        NnApiDelegate delegate = null;
        Interpreter interpreter = null;
        try {
            NnApiDelegate.Options delegateOptions = new NnApiDelegate.Options()
                    .setAcceleratorName(accelerator)
                    .setUseNnapiCpu(false)
                    .setAllowFp16(false)
                    .setMaxNumberOfDelegatedPartitions(1);
            delegate = new NnApiDelegate(delegateOptions);
            Interpreter.Options options = new Interpreter.Options()
                    .setUseXNNPACK(false)
                    .addDelegate(delegate);
            interpreter = new Interpreter(modelBuffer(model), options);

            int planNodes = ExecutionPlanInspector.length(interpreter);
            report.append("delegatedPlanNodes=").append(planNodes).append('\n');
            report.append("nnapiErrno=").append(delegate.getNnapiErrno()).append('\n');
            if (planNodes != 1) {
                return report.append("fullyDelegated=false\nstatus=PARTIAL_OR_NO_DELEGATION\n")
                        .toString();
            }

            float actual = runInference(interpreter, int4);
            float error = Math.abs(actual - EXPECTED);
            report.append("nnapiErrnoAfterInvoke=").append(delegate.getNnapiErrno()).append('\n');
            report.append("fullyDelegated=true\n");
            report.append(String.format(Locale.US, "expected=%.6f actual=%.6f error=%.6g\n",
                    EXPECTED, actual, error));
            return report.append(error <= 0.001f ? "status=PASS\n" : "status=RESULT_MISMATCH\n")
                    .toString();
        } catch (Throwable error) {
            if (delegate != null) {
                report.append("nnapiErrno=").append(delegate.getNnapiErrno()).append('\n');
            }
            return report.append("status=DELEGATE_ERROR\n")
                    .append(error.getClass().getSimpleName()).append(": ")
                    .append(error.getMessage()).append('\n').toString();
        } finally {
            if (interpreter != null) {
                interpreter.close();
            }
            if (delegate != null) {
                delegate.close();
            }
        }
    }

    private static float runInference(Interpreter interpreter, boolean int4) {
        if (int4) {
            float[][] input = new float[1][WIDTH];
            for (int i = 0; i < WIDTH; ++i) {
                input[0][i] = 1.0f;
            }
            float[][] result = new float[1][WIDTH];
            interpreter.run(input, result);
            return result[0][0];
        }

        byte[][] input = new byte[1][WIDTH];
        for (int i = 0; i < WIDTH; ++i) {
            input[0][i] = 16;
        }
        byte[][] result = new byte[1][WIDTH];
        interpreter.run(input, result);
        return result[0][0] * 0.0625f;
    }

    private byte[] loadModel(String asset) throws IOException {
        try (InputStream input = getAssets().open(asset);
             ByteArrayOutputStream output = new ByteArrayOutputStream()) {
            byte[] chunk = new byte[4096];
            int count;
            while ((count = input.read(chunk)) != -1) {
                output.write(chunk, 0, count);
            }
            String encoded = output.toString(StandardCharsets.US_ASCII.name()).replaceAll("\\s", "");
            return Base64.decode(encoded, Base64.DEFAULT);
        }
    }

    private static ByteBuffer modelBuffer(byte[] model) {
        ByteBuffer buffer = ByteBuffer.allocateDirect(model.length).order(ByteOrder.nativeOrder());
        buffer.put(model);
        buffer.rewind();
        return buffer;
    }
}
