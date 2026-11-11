package it.unibo.ai.didattica.competition.tablut.player;

/**
 * Stub placeholder for the ONNX Runtime inference wrapper (Task 4).
 * Compile-time substitute so MCTS.java builds before ONNX Runtime is added.
 * Passing null to MCTS triggers bootstrap mode (heuristic evaluation); passing
 * a real NeuralNet instance requires completing Task 3 (adding the ONNX JAR).
 */
public class NeuralNet {

    public static class NNOutput {
        /** Softmax probability over all 2592 possible action indices. */
        public final float[] policy;
        /** Position value from the current player's perspective, in [-1, +1]. */
        public final float   value;

        NNOutput(float[] policy, float value) {
            this.policy = policy;
            this.value  = value;
        }
    }

    public NeuralNet(String modelPath) {
        throw new UnsupportedOperationException(
            "ONNX Runtime not yet configured — complete Task 3 first");
    }

    public NNOutput predict(float[] encodedState) {
        throw new UnsupportedOperationException(
            "ONNX Runtime not yet configured");
    }
}
