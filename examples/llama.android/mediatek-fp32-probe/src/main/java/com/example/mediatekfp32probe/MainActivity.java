package com.example.mediatekfp32probe;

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
import org.tensorflow.lite.gpu.GpuDelegate;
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
    private static final int WIDTH = 16;
    private static final float EXPECTED = 1.0001f * 0.75f;
    private static final float TOLERANCE = 2.0e-5f;

    private TextView output;
    private Button runButton;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(32, 32, 32, 32);
        content.setBackgroundColor(Color.rgb(238, 245, 241));

        TextView title = new TextView(this);
        title.setText("MediaTek FP32 Matmul Probe");
        title.setTextSize(22);
        title.setTextColor(Color.rgb(16, 42, 42));
        title.setGravity(Gravity.CENTER_HORIZONTAL);
        content.addView(title, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        runButton = new Button(this);
        runButton.setText("Run forced accelerator test");
        runButton.setOnClickListener(view -> runProbe());
        content.addView(runButton, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        output = new TextView(this);
        output.setText("The test disables XNNPACK and FP16 relaxation.\n");
        output.setTextSize(14);
        output.setTextColor(Color.rgb(20, 35, 35));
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
                report = probe();
            } catch (Throwable error) {
                report = "status=APP_ERROR\n" + error.getClass().getSimpleName() + ": " + error.getMessage();
            }
            String finalReport = report;
            Log.i("MediaTekFp32Probe", finalReport.replace('\n', ' '));
            runOnUiThread(() -> {
                output.setText(finalReport);
                runButton.setEnabled(true);
            });
        }, "fp32-probe").start();
    }

    private String probe() throws IOException {
        byte[] model = loadModel();
        int baselinePlanNodes;
        Interpreter.Options baselineOptions = new Interpreter.Options().setUseXNNPACK(false);
        try (Interpreter baseline = new Interpreter(modelBuffer(model), baselineOptions)) {
            baselinePlanNodes = ExecutionPlanInspector.length(baseline);
        }

        StringBuilder report = new StringBuilder();
        report.append("model=2x FULLY_CONNECTED FLOAT32\n");
        report.append("baselinePlanNodes=").append(baselinePlanNodes).append('\n');
        report.append("allowFp16=false\nuseXNNPACK=false\n\n");
        if (baselinePlanNodes != 2) {
            return report.append("status=INVALID_BASELINE_PLAN\n").toString();
        }

        report.append(probeGpuDelegate(model, baselinePlanNodes)).append('\n');
        for (String accelerator : ACCELERATORS) {
            String result = probeAccelerator(model, accelerator, baselinePlanNodes);
            report.append(result).append('\n');
        }
        return report.toString();
    }

    private String probeGpuDelegate(byte[] model, int baselinePlanNodes) {
        StringBuilder report = new StringBuilder("delegate=tflite-gpu\n");
        GpuDelegate delegate = null;
        Interpreter interpreter = null;
        try {
            GpuDelegate.Options delegateOptions = new GpuDelegate.Options();
            delegateOptions.setPrecisionLossAllowed(false);
            delegate = new GpuDelegate(delegateOptions);
            Interpreter.Options options = new Interpreter.Options()
                    .setUseXNNPACK(false)
                    .addDelegate(delegate);
            interpreter = new Interpreter(modelBuffer(model), options);

            int delegatedPlanNodes = ExecutionPlanInspector.length(interpreter);
            report.append("baselinePlanNodes=").append(baselinePlanNodes).append('\n');
            report.append("delegatedPlanNodes=").append(delegatedPlanNodes).append('\n');
            if (delegatedPlanNodes != 1) {
                return report.append("fullyDelegated=false\nstatus=PARTIAL_OR_NO_DELEGATION\n").toString();
            }

            float[][] input = makeInput();
            float[][] result = new float[1][WIDTH];
            interpreter.run(input, result);
            return appendResult(report, result);
        } catch (Throwable error) {
            return report.append("status=DELEGATE_ERROR\n")
                    .append(error.getClass().getSimpleName()).append(": ").append(error.getMessage()).append('\n')
                    .toString();
        } finally {
            if (interpreter != null) {
                interpreter.close();
            }
            if (delegate != null) {
                delegate.close();
            }
        }
    }

    private String probeAccelerator(byte[] model, String accelerator, int baselinePlanNodes) {
        StringBuilder report = new StringBuilder();
        report.append("accelerator=").append(accelerator).append('\n');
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

            int delegatedPlanNodes = ExecutionPlanInspector.length(interpreter);
            report.append("baselinePlanNodes=").append(baselinePlanNodes).append('\n');
            report.append("delegatedPlanNodes=").append(delegatedPlanNodes).append('\n');
            report.append("nnapiErrno=").append(delegate.getNnapiErrno()).append('\n');
            if (delegatedPlanNodes != 1) {
                return report.append("fullyDelegated=false\nstatus=PARTIAL_OR_NO_DELEGATION\n").toString();
            }

            float[][] input = makeInput();
            float[][] result = new float[1][WIDTH];
            interpreter.run(input, result);

            report.append("nnapiErrnoAfterInvoke=").append(delegate.getNnapiErrno()).append('\n');
            return appendResult(report, result);
        } catch (Throwable error) {
            if (delegate != null) {
                report.append("nnapiErrno=").append(delegate.getNnapiErrno()).append('\n');
            }
            return report.append("status=DELEGATE_ERROR\n")
                    .append(error.getClass().getSimpleName()).append(": ").append(error.getMessage()).append('\n')
                    .toString();
        } finally {
            if (interpreter != null) {
                interpreter.close();
            }
            if (delegate != null) {
                delegate.close();
            }
        }
    }

    private static float[][] makeInput() {
        float[][] input = new float[1][WIDTH];
        for (int i = 0; i < WIDTH; ++i) {
            input[0][i] = 1.0f;
        }
        return input;
    }

    private static String appendResult(StringBuilder report, float[][] result) {
        float maxError = 0.0f;
        for (int i = 0; i < WIDTH; ++i) {
            maxError = Math.max(maxError, Math.abs(result[0][i] - EXPECTED));
        }
        report.append("fullyDelegated=true\n");
        report.append(String.format(Locale.US, "expected=%.8f\nactual=%.8f\nmaxError=%.8g\n",
                EXPECTED, result[0][0], maxError));
        return report.append(maxError <= TOLERANCE ? "status=PASS\n" : "status=FP32_RESULT_MISMATCH\n")
                .toString();
    }

    private byte[] loadModel() throws IOException {
        try (InputStream input = getAssets().open("fp32_fc.tflite.b64");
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
