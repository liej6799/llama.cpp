package org.tensorflow.lite;

/** Diagnostic access to TFLite 2.16.1's package-private execution plan. */
public final class ExecutionPlanInspector {
    private ExecutionPlanInspector() {
    }

    public static int length(Interpreter interpreter) {
        return interpreter.getExecutionPlanLength();
    }
}
