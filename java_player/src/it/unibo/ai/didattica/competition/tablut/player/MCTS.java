package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.util.ArrayList;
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
     * For TablutPlayer (time-based): pass Integer.MAX_VALUE for maxSimulations.
     */
    public SearchResult search(State root, long timeLimitMs, int maxSimulations) {
        return search(root, timeLimitMs, maxSimulations, RepetitionHistory.EMPTY);
    }

    SearchResult search(State root, long timeLimitMs, int maxSimulations, RepetitionHistory history) {
        Turn turn = root.getTurn();
        if (turn != Turn.WHITE && turn != Turn.BLACK)
            return new SearchResult(null, new float[StateEncoder.NUM_ACTIONS]);
        MCTSNode rootNode = new MCTSNode(root, null, null, 1.0);
        rootNode.setRootHistory(history);
        long deadline = timeLimitMs == Long.MAX_VALUE
                ? Long.MAX_VALUE : System.currentTimeMillis() + timeLimitMs;

        Action win = prepareRoot(rootNode);
        if (win != null) {
            float[] policy = new float[StateEncoder.NUM_ACTIONS];
            policy[StateEncoder.encodeAction(win)] = 1.0f;
            return new SearchResult(win, policy);
        }

        // The tactical pass counts against the budget. If it uses up the budget,
        // buildResult still has the filtered root moves to choose from.
        if (!rootNode.children.isEmpty() && maxSimulations > 0
                && System.currentTimeMillis() < deadline) {
            double value = evaluateExpanded(rootNode);
            backup(rootNode, value);

            for (int sims = 1; sims < maxSimulations && System.currentTimeMillis() < deadline; sims++) {
                MCTSNode leaf = select(rootNode);
                backup(leaf, expandAndEvaluate(leaf));
            }
        }

        return buildResult(rootNode);
    }

    /** Return an immediate win, or populate the root with tactically admissible moves. */
    private static Action prepareRoot(MCTSNode root) {
        List<MCTSNode> all = new ArrayList<>();
        for (Action move : MoveGenerator.generateMoves(root.state)) {
            State next = FastApply.apply(root.state, move);
            if (isWin(next)) return move;
            all.add(new MCTSNode(next, move, root, 0.0));
        }

        List<MCTSNode> safe = new ArrayList<>();
        for (MCTSNode child : all) {
            // A repetition ends the game before the opponent can reply.
            if (child.isRepetitionDraw() || !hasImmediateWin(child.state))
                safe.add(child);
        }
        // Don't discard all moves in a position with no way to stop the threat.
        for (MCTSNode child : safe.isEmpty() ? all : safe)
            root.children.put(StateEncoder.encodeAction(child.actionFromParent), child);
        return null;
    }

    private static boolean hasImmediateWin(State state) {
        Pawn[][] board = state.getBoard();
        if (state.getTurn() == Turn.WHITE) {
            for (Action reply : MoveGenerator.generateMoves(state)) {
                if (board[reply.getRowFrom()][reply.getColumnFrom()] == Pawn.KING
                        && FastApply.isBorder(reply.getRowTo(), reply.getColumnTo()))
                    return true;
            }
            return false;
        }

        // Only a Black pawn that lands next to the king can capture it.
        int[] king = FastApply.findKing(board);
        if (king == null) return false;
        for (Action reply : MoveGenerator.generateMoves(state)) {
            if (Math.abs(reply.getRowTo() - king[0])
                    + Math.abs(reply.getColumnTo() - king[1]) != 1)
                continue;
            if (isWin(FastApply.apply(state, reply))) return true;
        }
        return false;
    }

    private static boolean isWin(State state) {
        Turn turn = state.getTurn();
        return turn == Turn.WHITEWIN || turn == Turn.BLACKWIN;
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
        // The referee is authoritative at the root (e.g. a server with custom draw rules).
        if (t == Turn.DRAW || (node.parent != null && node.isRepetitionDraw())) return 0.0;

        List<Action> moves = MoveGenerator.generateMoves(node.state);
        // No move is a forfeit in evaluation, not a draw.
        if (moves.isEmpty()) { node.expanded = true; return -1.0; }

        for (Action move : moves) {
            State child = FastApply.apply(node.state, move);
            node.children.put(StateEncoder.encodeAction(move), new MCTSNode(child, move, node, 0.0));
        }
        return evaluateExpanded(node);
    }

    private double evaluateExpanded(MCTSNode node) {
        node.expanded = true;
        int moveCount = node.children.size();
        if (nn != null) {
            NeuralNet.NNOutput out = nn.predict(StateEncoder.encode(node.state));
            // At the root, normalize over the moves that survived the tactical check.
            double sum = 0.0;
            for (int index : node.children.keySet()) sum += out.policy[index];
            for (Map.Entry<Integer, MCTSNode> entry : node.children.entrySet())
                entry.getValue().prior = sum > 0 ? out.policy[entry.getKey()] / sum : 1.0 / moveCount;
            return out.value;
        }

        double uniformPrior = 1.0 / moveCount;
        for (MCTSNode child : node.children.values()) child.prior = uniformPrior;
        // Heuristic value from the perspective of the current player
        int raw = Heuristic.evaluate(node.state, node.state.getTurn());
        // Reserve +/-1 for terminal results, while retaining a useful positional signal.
        return Math.tanh(raw / 500.0);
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

        return new SearchResult(best, policy);
    }
}
