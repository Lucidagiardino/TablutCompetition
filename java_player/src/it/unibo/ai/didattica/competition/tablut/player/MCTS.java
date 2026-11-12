package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.util.List;
import java.util.Map;

public class MCTS {

    private static final double C_PUCT = 1.5;

    public static class SearchResult {
        public final Action  bestAction;
        /** Normalized visit-count distribution over all 2592 action indices. */
        public final float[] policyTarget;

        SearchResult(Action bestAction, float[] policyTarget) {
            this.bestAction   = bestAction;
            this.policyTarget = policyTarget;
        }
    }

    private final NeuralNet nn; // null → bootstrap mode: uniform priors + heuristic value

    /** Bootstrap constructor — no NN; uses Heuristic.evaluate() for leaf values. */
    public MCTS() { this.nn = null; }

    public MCTS(NeuralNet nn) { this.nn = nn; }

    /**
     * Run MCTS from {@code root} until either {@code timeLimitMs} elapses OR
     * {@code maxSimulations} complete, whichever comes first.
     *
     * For AlphaZeroPlayer (time-based): pass Integer.MAX_VALUE for maxSimulations.
     * For SelfPlayRunner (count-based): pass Long.MAX_VALUE for timeLimitMs.
     */
    public SearchResult search(State root, long timeLimitMs, int maxSimulations) {
        MCTSNode rootNode = new MCTSNode(root, null, null, 1.0);
        long deadline = timeLimitMs == Long.MAX_VALUE
        ? Long.MAX_VALUE
        : System.currentTimeMillis() + timeLimitMs;        int  sims     = 0;

        while (sims < maxSimulations && System.currentTimeMillis() < deadline) {
            MCTSNode leaf  = select(rootNode);
            double   value = expandAndEvaluate(leaf);
            backup(leaf, value);
            sims++;
        }

        return buildResult(rootNode);
    }

    // ── Selection ─────────────────────────────────────────────────────────────

    private MCTSNode select(MCTSNode node) {
        while (node.expanded && !node.children.isEmpty()) {
            Turn t = node.state.getTurn();
            if (t == Turn.WHITEWIN || t == Turn.BLACKWIN || t == Turn.DRAW) break;
            node = bestChild(node);
        }
        return node;
    }

    private MCTSNode bestChild(MCTSNode node) {
        MCTSNode best      = null;
        double   bestScore = Double.NEGATIVE_INFINITY;
        for (MCTSNode child : node.children.values()) {
            double score = child.ucbFromParent(C_PUCT, node.visitCount);
            if (score > bestScore) { bestScore = score; best = child; }
        }
        return best;
    }

    // ── Expansion + evaluation ────────────────────────────────────────────────

    /**
     * Expand the given leaf and return a value from that node's current-player
     * perspective, in [-1, +1].
     *
     * Value semantics (negamax convention):
     *  -1.0 → the player to move here has LOST (used for both WHITEWIN and BLACKWIN)
     *   0.0 → draw
     *  +1.0 → the player to move here has WON (unreachable from a terminal marker,
     *          but returned by heuristic/NN when position is overwhelmingly winning)
     */
    private double expandAndEvaluate(MCTSNode node) {
        Turn t = node.state.getTurn();

        // Terminal: player who would move next has lost
        if (t == Turn.WHITEWIN || t == Turn.BLACKWIN) return -1.0;
        if (t == Turn.DRAW) return 0.0;

        List<Action> moves = MoveGenerator.generateMoves(node.state);
        if (moves.isEmpty()) { node.expanded = true; return 0.0; }

        if (nn != null) {
            return expandWithNN(node, moves);
        } else {
            return expandBootstrap(node, moves);
        }
    }

    private double expandBootstrap(MCTSNode node, List<Action> moves) {
        double uniformPrior = 1.0 / moves.size();
        for (Action a : moves) {
            State child     = FastApply.apply(node.state, a);
            int   actionIdx = StateEncoder.encodeAction(a);
            node.children.put(actionIdx, new MCTSNode(child, a, node, uniformPrior));
        }
        node.expanded = true;

        // Heuristic value from the perspective of the current player
        int raw = Heuristic.evaluate(node.state, node.state.getTurn());
        return Math.max(-1.0, Math.min(1.0, (double) raw / Heuristic.WIN_SCORE));
    }

    private double expandWithNN(MCTSNode node, List<Action> moves) {
        float[]              tensor = StateEncoder.encode(node.state);
        NeuralNet.NNOutput   out    = nn.predict(tensor);

        // Renormalise policy over legal moves only
        int[]  indices = new int[moves.size()];
        double sum     = 0;
        for (int i = 0; i < moves.size(); i++) {
            indices[i] = StateEncoder.encodeAction(moves.get(i));
            sum += out.policy[indices[i]];
        }
        for (int i = 0; i < moves.size(); i++) {
            double prior = sum > 0 ? out.policy[indices[i]] / sum : 1.0 / moves.size();
            State  child = FastApply.apply(node.state, moves.get(i));
            node.children.put(indices[i], new MCTSNode(child, moves.get(i), node, prior));
        }
        node.expanded = true;

        // NN value is from the current player's perspective (tanh output)
        return out.value;
    }

    // ── Backup ────────────────────────────────────────────────────────────────

    /**
     * Propagate {@code value} (from leaf's current-player perspective) up to root.
     * Sign is flipped at each level because parent and child are always opponents.
     */
    private void backup(MCTSNode leaf, double value) {
        MCTSNode cur = leaf;
        while (cur != null) {
            cur.visitCount++;
            cur.totalValue += value;
            value = -value;
            cur   = cur.parent;
        }
    }

    // ── Result construction ───────────────────────────────────────────────────

    private SearchResult buildResult(MCTSNode root) {
        Action best          = null;
        int    maxVisits     = -1;
        int    totalChildren = 0;

        for (MCTSNode child : root.children.values())
            totalChildren += child.visitCount;

        float[] policy = new float[StateEncoder.NUM_ACTIONS];

        for (Map.Entry<Integer, MCTSNode> entry : root.children.entrySet()) {
            MCTSNode child = entry.getValue();
            if (totalChildren > 0)
                policy[entry.getKey()] = (float) child.visitCount / totalChildren;
            if (child.visitCount > maxVisits) {
                maxVisits = child.visitCount;
                best      = child.actionFromParent;
            }
        }

        // Fallback when tree was never expanded (shouldn't happen in practice)
        if (best == null) {
            List<Action> moves = MoveGenerator.generateMoves(root.state);
            if (!moves.isEmpty()) best = moves.get(0);
        }

        return new SearchResult(best, policy);
    }
}
