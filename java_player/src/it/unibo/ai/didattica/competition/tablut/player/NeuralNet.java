package it.unibo.ai.didattica.competition.tablut.player;

import java.lang.reflect.Method;
import java.nio.FloatBuffer;
import java.util.Collections;

/**
 * Optional ONNX Runtime integration. The runtime JAR must be on the classpath;
 * reflection keeps the bootstrap player usable without that dependency.
 */
public class NeuralNet implements AutoCloseable {
    public static class NNOutput {
        public final float[] policy;
        public final float value;
        NNOutput(float[] policy, float value) {
            this.policy = policy;
            this.value = value;
        }
    }

    private final Object environment;
    private final Object session;
    private final Class<?> environmentClass;
    private final Class<?> tensorClass;

    public NeuralNet(String modelPath) {
        try {
            environmentClass = Class.forName("ai.onnxruntime.OrtEnvironment");
            tensorClass = Class.forName("ai.onnxruntime.OnnxTensor");
            Class<?> optionsClass = Class.forName("ai.onnxruntime.OrtSession$SessionOptions");
            environment = environmentClass.getMethod("getEnvironment").invoke(null);
            Object options = optionsClass.getConstructor().newInstance();
            try {
                session = environmentClass.getMethod("createSession", String.class, optionsClass)
                        .invoke(environment, modelPath, options);
            } finally {
                ((AutoCloseable) options).close();
            }
        } catch (Exception e) {
            throw new IllegalStateException("Cannot load ONNX model; add onnxruntime to the Java classpath: "
                    + modelPath, e);
        }
    }

    public NNOutput predict(float[] encodedState) {
        if (encodedState.length != StateEncoder.TENSOR_SIZE)
            throw new IllegalArgumentException("Expected 405 state values");
        try {
            Method createTensor = tensorClass.getMethod("createTensor", environmentClass,
                    FloatBuffer.class, long[].class);
            Object tensor = createTensor.invoke(null, environment, FloatBuffer.wrap(encodedState),
                    new long[]{1, 405});
            try {
                Object result = session.getClass().getMethod("run", java.util.Map.class)
                        .invoke(session, Collections.singletonMap("state", tensor));
                try {
                    Method get = result.getClass().getMethod("get", int.class);
                    Object policyValue = get.invoke(result, 0);
                    Object valueValue = get.invoke(result, 1);
                    float[] logits = ((float[][]) policyValue.getClass().getMethod("getValue")
                            .invoke(policyValue))[0];
                    float value = ((float[][]) valueValue.getClass().getMethod("getValue")
                            .invoke(valueValue))[0][0];
                    if (logits.length != StateEncoder.NUM_ACTIONS || !Float.isFinite(value))
                        throw new IllegalStateException("Unexpected ONNX output");
                    float max = Float.NEGATIVE_INFINITY;
                    for (float logit : logits) {
                        if (!Float.isFinite(logit)) throw new IllegalStateException("Non-finite policy");
                        max = Math.max(max, logit);
                    }
                    float[] policy = new float[logits.length];
                    double sum = 0;
                    for (int i = 0; i < logits.length; i++) {
                        policy[i] = (float) Math.exp(logits[i] - max);
                        sum += policy[i];
                    }
                    for (int i = 0; i < policy.length; i++) policy[i] /= sum;
                    return new NNOutput(policy, value);
                } finally {
                    ((AutoCloseable) result).close();
                }
            } finally {
                ((AutoCloseable) tensor).close();
            }
        } catch (Exception e) {
            throw new IllegalStateException("ONNX inference failed", e);
        }
    }

    @Override
    public void close() {
        try {
            ((AutoCloseable) session).close();
        } catch (Exception e) {
            throw new IllegalStateException("Could not close ONNX session", e);
        }
    }
}
