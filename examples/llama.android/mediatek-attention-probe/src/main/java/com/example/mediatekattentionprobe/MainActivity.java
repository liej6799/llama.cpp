package com.example.mediatekattentionprobe;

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
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

public final class MainActivity extends Activity {
    private static final String ACCELERATOR = "mtk-mdla_shim";
    private static final int TOKENS = 16;
    private static final int HEAD_DIM = 16;
    private static final float SCALE = 0.25f;
    private static final float CPU_TOLERANCE = 1.0e-5f;
    private static final float NPU_TOLERANCE = 2.0e-2f;

    private TextView output;
    private Button runButton;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(32, 32, 32, 32);
        content.setBackgroundColor(Color.rgb(244, 240, 252));

        TextView title = new TextView(this);
        title.setText("MediaTek Attention Probe");
        title.setTextSize(22);
        title.setTextColor(Color.rgb(33, 20, 61));
        title.setGravity(Gravity.CENTER_HORIZONTAL);
        content.addView(title, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        runButton = new Button(this);
        runButton.setText("Run forced MDLA test");
        runButton.setOnClickListener(view -> runProbe());
        content.addView(runButton, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        output = new TextView(this);
        output.setText("The test requires one complete NNAPI delegate partition.\n");
        output.setTextSize(14);
        output.setTextColor(Color.rgb(33, 20, 61));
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
            Log.i("MediaTekAttentionProbe", finalReport.replace('\n', ' '));
            runOnUiThread(() -> {
                output.setText(finalReport);
                runButton.setEnabled(true);
            });
        }, "attention-probe").start();
    }

    private String probe() throws IOException {
        byte[] model = loadModel();
        float[][][][] query = makeInput(3, 5, 19, 9);
        float[][][][] key = makeInput(7, 2, 17, 8);
        float[][][][] value = makeInput(11, 3, 23, 11);
        float[][][][] expected = reference(query, key, value);

        StringBuilder report = new StringBuilder();
        report.append("model=BATCH_MATMUL -> MUL -> SOFTMAX -> BATCH_MATMUL\n");
        report.append("shape=[1,1,16,16]\nscale=0.25\n");
        report.append("accelerator=").append(ACCELERATOR).append('\n');
        report.append("allowFp16=true\nuseNnapiCpu=false\nuseXNNPACK=false\n\n");

        Interpreter.Options baselineOptions = new Interpreter.Options().setUseXNNPACK(false);
        try (Interpreter baseline = new Interpreter(modelBuffer(model), baselineOptions)) {
            int baselinePlanNodes = ExecutionPlanInspector.length(baseline);
            report.append("baselinePlanNodes=").append(baselinePlanNodes).append('\n');
            if (baselinePlanNodes != 4) {
                return report.append("status=INVALID_BASELINE_PLAN\n").toString();
            }
            float[][][][] result = run(baseline, query, key, value);
            float maxError = maxError(result, expected);
            report.append(String.format(Locale.US, "baselineMaxError=%.8g\n", maxError));
            if (maxError > CPU_TOLERANCE) {
                return report.append("status=CPU_RESULT_MISMATCH\n").toString();
            }
        }

        NnApiDelegate delegate = null;
        Interpreter interpreter = null;
        try {
            NnApiDelegate.Options delegateOptions = new NnApiDelegate.Options()
                    .setAcceleratorName(ACCELERATOR)
                    .setUseNnapiCpu(false)
                    .setAllowFp16(true)
                    .setMaxNumberOfDelegatedPartitions(1);
            delegate = new NnApiDelegate(delegateOptions);
            Interpreter.Options options = new Interpreter.Options()
                    .setUseXNNPACK(false)
                    .addDelegate(delegate);
            interpreter = new Interpreter(modelBuffer(model), options);

            int delegatedPlanNodes = ExecutionPlanInspector.length(interpreter);
            report.append("delegatedPlanNodes=").append(delegatedPlanNodes).append('\n');
            report.append("nnapiErrno=").append(delegate.getNnapiErrno()).append('\n');
            boolean fullyDelegated = delegatedPlanNodes == 1;

            float[][][][] result = run(interpreter, query, key, value);
            float maxError = maxError(result, expected);
            report.append("nnapiErrnoAfterInvoke=").append(delegate.getNnapiErrno()).append('\n');
            report.append("fullyDelegated=").append(fullyDelegated).append('\n');
            report.append(String.format(Locale.US,
                    "expected0=%.8f\nactual0=%.8f\nmaxError=%.8g\n",
                    expected[0][0][0][0], result[0][0][0][0], maxError));
            if (maxError > NPU_TOLERANCE) {
                return report.append("status=NPU_RESULT_MISMATCH\n").toString();
            }
            return report.append(fullyDelegated ? "status=PASS\n" : "status=PARTIAL_DELEGATION\n").toString();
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

    private static float[][][][] run(
            Interpreter interpreter, float[][][][] query, float[][][][] key, float[][][][] value) {
        float[][][][] result = new float[1][1][TOKENS][HEAD_DIM];
        Map<Integer, Object> outputs = new HashMap<>();
        outputs.put(0, result);
        interpreter.runForMultipleInputsOutputs(new Object[]{query, key, value}, outputs);
        return result;
    }

    private static float[][][][] makeInput(int tokenFactor, int channelFactor, int modulus, int offset) {
        float[][][][] result = new float[1][1][TOKENS][HEAD_DIM];
        for (int token = 0; token < TOKENS; ++token) {
            for (int channel = 0; channel < HEAD_DIM; ++channel) {
                result[0][0][token][channel] =
                        ((token * tokenFactor + channel * channelFactor) % modulus - offset) / 16.0f;
            }
        }
        return result;
    }

    private static float[][][][] reference(
            float[][][][] query, float[][][][] key, float[][][][] value) {
        float[][] scores = new float[TOKENS][TOKENS];
        float[][][][] result = new float[1][1][TOKENS][HEAD_DIM];
        for (int queryToken = 0; queryToken < TOKENS; ++queryToken) {
            float maximum = -Float.MAX_VALUE;
            for (int keyToken = 0; keyToken < TOKENS; ++keyToken) {
                float score = 0.0f;
                for (int channel = 0; channel < HEAD_DIM; ++channel) {
                    score += query[0][0][queryToken][channel] * key[0][0][keyToken][channel];
                }
                scores[queryToken][keyToken] = score * SCALE;
                maximum = Math.max(maximum, scores[queryToken][keyToken]);
            }

            float sum = 0.0f;
            for (int keyToken = 0; keyToken < TOKENS; ++keyToken) {
                scores[queryToken][keyToken] = (float) Math.exp(scores[queryToken][keyToken] - maximum);
                sum += scores[queryToken][keyToken];
            }
            for (int keyToken = 0; keyToken < TOKENS; ++keyToken) {
                float probability = scores[queryToken][keyToken] / sum;
                for (int channel = 0; channel < HEAD_DIM; ++channel) {
                    result[0][0][queryToken][channel] += probability * value[0][0][keyToken][channel];
                }
            }
        }
        return result;
    }

    private static float maxError(float[][][][] actual, float[][][][] expected) {
        float maxError = 0.0f;
        for (int token = 0; token < TOKENS; ++token) {
            for (int channel = 0; channel < HEAD_DIM; ++channel) {
                maxError = Math.max(maxError,
                        Math.abs(actual[0][0][token][channel] - expected[0][0][token][channel]));
            }
        }
        return maxError;
    }

    private byte[] loadModel() throws IOException {
        try (InputStream input = getAssets().open("attention.tflite.b64");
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
