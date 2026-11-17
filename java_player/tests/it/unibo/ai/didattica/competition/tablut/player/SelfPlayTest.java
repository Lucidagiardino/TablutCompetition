package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;

import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

/** Dependency-free regression tests; run with java_player/test-self-play.sh. */
public class SelfPlayTest {
    public static void main(String[] args) throws Exception {
        testRootNoise();
        testMoveSampling();
        testSearchModes();
        testRuleRegressions();
        System.out.println("Self-play tests passed");
    }

    private static void testRuleRegressions() throws Exception {
        State state = SelfPlayRunner.createInitialState();
        State.Pawn[][] board = state.getBoard();
        for (int r = 0; r < 9; r++)
            Arrays.fill(board[r], State.Pawn.EMPTY);
        board[4][4] = State.Pawn.THRONE;
        board[1][0] = State.Pawn.KING;
        state.setTurn(State.Turn.WHITE);
        Action corner = new Action("a2", "a1", State.Turn.WHITE);
        check(FastApply.apply(state, corner).getTurn() == State.Turn.WHITEWIN,
                "King reaching a corner must win");

        board[1][0] = State.Pawn.EMPTY;
        board[0][3] = State.Pawn.BLACK;
        state.setTurn(State.Turn.BLACK);
        for (Action action : MoveGenerator.generateMoves(state))
            check(!(action.getFrom().equals("d1") && action.getTo().equals("d9")),
                    "Long citadel-to-citadel moves must not be generated");
    }

    private static void testRootNoise() {
        State state = SelfPlayRunner.createInitialState();
        MCTSNode root = new MCTSNode(state, null, null, 1.0);
        for (int i = 0; i < 20; i++)
            root.children.put(i, new MCTSNode(state, null, root, 0.05));
        MCTS.addRootNoise(root, new Random(42));
        double sum = 0;
        boolean changed = false;
        for (MCTSNode child : root.children.values()) {
            check(Double.isFinite(child.prior) && child.prior >= 0.75 * 0.05,
                    "Root noise must preserve nonnegative mixed priors");
            changed |= Math.abs(child.prior - 0.05) > 1e-6;
            sum += child.prior;
        }
        check(Math.abs(sum - 1.0) < 1e-12, "Noisy priors must sum to one");
        check(changed, "Noise must vary the uniform priors");
        MCTS.addRootNoise(new MCTSNode(state, null, null, 1.0), new Random(42));
    }

    private static void testMoveSampling() throws Exception {
        State state = SelfPlayRunner.createInitialState();
        List<Action> moves = MoveGenerator.generateMoves(state);
        int first = StateEncoder.encodeAction(moves.get(0));
        int second = StateEncoder.encodeAction(moves.get(1));
        float[] policy = new float[StateEncoder.NUM_ACTIONS];
        policy[first] = 0.25f;
        policy[second] = 0.75f;
        float[] original = policy.clone();
        MCTS.SearchResult result = new MCTS.SearchResult(moves.get(1), policy);
        Random random = new Random(42);
        int firstCount = 0;
        for (int i = 0; i < 2000; i++) {
            int chosen = StateEncoder.encodeAction(
                    SelfPlayRunner.selectAction(state, result, 0, random));
            check(chosen == first || chosen == second, "Only visited moves may be sampled");
            if (chosen == first) firstCount++;
        }
        check(firstCount > 400 && firstCount < 600, "Sampling must follow visit proportions");
        check(Arrays.equals(policy, original), "Sampling must not change the policy target");
        check(SelfPlayRunner.selectAction(state, result, 24, random) == result.bestAction,
                "Later turns must play the most-visited move");
        MCTS.SearchResult empty = new MCTS.SearchResult(moves.get(0),
                new float[StateEncoder.NUM_ACTIONS]);
        check(SelfPlayRunner.selectAction(state, empty, 0, random) == empty.bestAction,
                "Empty visit counts must safely fall back to bestAction");
    }

    private static void testSearchModes() throws Exception {
        State state = SelfPlayRunner.createInitialState();
        MCTS mcts = new MCTS();
        MCTS.SearchResult deterministic = mcts.search(state, Long.MAX_VALUE, 100);
        MCTS.SearchResult seeded = mcts.searchForSelfPlay(state, 100, new Random(42));
        check(Arrays.equals(seeded.policyTarget,
                mcts.searchForSelfPlay(state, 100, new Random(42)).policyTarget),
                "The same seed must reproduce the search");
        Set<Integer> legal = new HashSet<>();
        for (Action action : MoveGenerator.generateMoves(state))
            legal.add(StateEncoder.encodeAction(action));
        Set<Integer> openings = new HashSet<>();
        Random random = new Random(1234);
        boolean differentSearch = false;
        for (int game = 0; game < 12; game++) {
            MCTS.SearchResult result = mcts.searchForSelfPlay(state, 100, random);
            double sum = 0;
            for (int i = 0; i < result.policyTarget.length; i++) {
                float p = result.policyTarget[i];
                check(Float.isFinite(p) && p >= 0, "Policy must be finite and nonnegative");
                check(p == 0 || legal.contains(i), "Policy may only contain legal actions");
                sum += p;
            }
            check(Math.abs(sum - 1.0) < 1e-5, "Policy must sum to one");
            differentSearch |= !Arrays.equals(result.policyTarget, deterministic.policyTarget);
            openings.add(StateEncoder.encodeAction(
                    SelfPlayRunner.selectAction(state, result, 0, random)));
        }
        check(differentSearch, "Root noise must change self-play search");
        check(openings.size() > 1, "Self-play must produce different openings");
        check(Arrays.equals(deterministic.policyTarget,
                mcts.search(state, Long.MAX_VALUE, 100).policyTarget),
                "Self-play must not change deterministic search");
        try {
            mcts.searchForSelfPlay(state, 1, new Random(42));
            throw new AssertionError("One simulation cannot produce a visit-count target");
        } catch (IllegalArgumentException expected) {
            // Expected: the first simulation only expands the root.
        }
    }

    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
