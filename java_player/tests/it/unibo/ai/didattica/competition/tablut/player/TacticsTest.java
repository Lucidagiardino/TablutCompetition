package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.util.Arrays;
import java.util.List;
import java.util.Random;

class TacticsTest {
    public static void main(String[] args) throws Exception {
        testImmediateWins();
        testForcedLoss();
        // Positions before the three avoidable losses in the round 4 vs. alpha-beta benchmark.
        replay(3, "e7-g7 f9-f6 g7-g9 d9-d7 f5-f4 a6-d6 e4-c4 d1-d4 c5-c6 d4-e4 c4-c5 i4-g4 "
                + "g9-g6 b5-b6 c5-c6 h5-h6 g5-f5 g4-g5 c6-c4 f1-f5 c4-c9 a5-d5", "c9-c6", 1);
        replay(8, "e7-h7 b5-b4 d5-d4 e8-b8 e6-d6 f9-f7 c5-c9 b8-c8 e5-c5 b4-c4 c5-c7 a6-a7 "
                + "c7-c8", "c4-c7", 1);
        replay(19, "e4-d4 a4-a3 d4-f4 d9-d6 e5-e4 d1-d4 g5-g6 d6-d5 f4-f2 i4-g4 e6-b6 d5-d6 "
                + "f2-h2 f1-f4 h2-h4 d6-e6 h4-h3 f9-f6 b6-d6 a6-c6 h3-h4 h5-h9 h4-h2 i5-i2 "
                + "h2-h3 i2-i3 g6-g8 e1-d1 h3-h2 i3-i2", "e3-f3", 12);
        System.out.println("Root tactics tests passed");
    }

    private static void testImmediateWins() {
        State escape = emptyBoard(Turn.WHITE);
        escape.getBoard()[1][0] = Pawn.KING; // a2-a1
        checkImmediateWin(escape, Turn.WHITEWIN);

        State capture = emptyBoard(Turn.BLACK);
        capture.getBoard()[2][2] = Pawn.KING;
        capture.getBoard()[2][1] = Pawn.BLACK;
        capture.getBoard()[1][3] = Pawn.BLACK; // d2-d3
        checkImmediateWin(capture, Turn.BLACKWIN);
    }

    private static void checkImmediateWin(State state, Turn winner) {
        MCTS mcts = new MCTS();
        for (MCTS.SearchResult result : List.of(mcts.search(state, 0, 1),
                mcts.searchForSelfPlay(state, 2, new Random(42)))) {
            check(FastApply.apply(state, result.bestAction).getTurn() == winner, "Must win in one");
            int index = StateEncoder.encodeAction(result.bestAction);
            for (int i = 0; i < result.policyTarget.length; i++)
                check(result.policyTarget[i] == (i == index ? 1.0f : 0.0f),
                        "Immediate win must have a one-hot target");
        }
    }

    private static void testForcedLoss() {
        State state = emptyBoard(Turn.BLACK);
        state.getBoard()[1][1] = Pawn.KING;
        state.getBoard()[6][6] = Pawn.BLACK; // cannot block the king's escapes
        List<Action> moves = MoveGenerator.generateMoves(state);
        check(!moves.isEmpty(), "Forced-loss fixture must have legal moves");
        for (Action move : moves)
            check(allowsWin(FastApply.apply(state, move)), "Fixture is not a forced loss");
        MCTS mcts = new MCTS();
        RepetitionHistory history = RepetitionHistory.EMPTY;
        checkLegalPolicy(state, history, mcts.searchForSelfPlay(state, 2, new Random(42)), false);

        // If one of those moves repeats, White does not get to escape on the next turn.
        Action draw = moves.get(0);
        history = history.afterMove(FastApply.apply(state, draw)).afterMove(state);
        MCTS.SearchResult result = mcts.searchForSelfPlay(state, 2, new Random(42), history);
        check(StateEncoder.encodeAction(result.bestAction) == StateEncoder.encodeAction(draw),
                "A repetition draw must not be treated as an immediate loss");
        checkLegalPolicy(state, history, result, true);
    }

    private static void replay(int game, String moves, String blunder, int safeCount) throws Exception {
        State state = SelfPlayRunner.createInitialState();
        RepetitionHistory history = RepetitionHistory.EMPTY;
        for (String move : moves.split(" ")) {
            state = FastApply.apply(state, action(state, move));
            history = history.afterMove(state);
            check(!history.isDraw(), "Unexpected repetition in game " + game);
        }
        check(allowsWin(FastApply.apply(state, action(state, blunder))),
                "Recorded blunder no longer loses immediately in game " + game);
        int safe = 0;
        for (Action move : MoveGenerator.generateMoves(state))
            if (isSafe(state, history, move)) safe++;
        check(safe == safeCount, "Unexpected number of defenses in game " + game);

        MCTS mcts = new MCTS();
        check(isSafe(state, history, mcts.search(state, 0, 2, history).bestAction),
                "Fallback picks a losing move in game " + game);
        checkLegalPolicy(state, history, mcts.search(state, Long.MAX_VALUE, 20, history), true);
        checkLegalPolicy(state, history, mcts.searchForSelfPlay(state, 20, new Random(42), history),
                true);
    }

    private static void checkLegalPolicy(State state, RepetitionHistory history,
                                         MCTS.SearchResult result, boolean requireSafe) {
        check(result.bestAction != null, "Must choose a move");
        if (requireSafe)
            check(isSafe(state, history, result.bestAction), "Search picked an immediate loss");
        double sum = 0;
        for (Action move : MoveGenerator.generateMoves(state)) {
            float p = result.policyTarget[StateEncoder.encodeAction(move)];
            if (requireSafe && !isSafe(state, history, move))
                check(p == 0, "An immediate loss leaked into the policy target");
            sum += p;
        }
        check(Math.abs(sum - 1) < 1e-5, "Policy must be normalized over legal moves");
    }

    private static boolean isSafe(State state, RepetitionHistory history, Action move) {
        State next = FastApply.apply(state, move);
        return history.afterMove(next).isDraw() || !allowsWin(next);
    }

    private static boolean allowsWin(State state) {
        for (Action reply : MoveGenerator.generateMoves(state)) {
            Turn turn = FastApply.apply(state, reply).getTurn();
            if (turn == Turn.WHITEWIN || turn == Turn.BLACKWIN) return true;
        }
        return false;
    }

    private static Action action(State state, String move) throws Exception {
        String[] squares = move.split("-");
        return new Action(squares[0], squares[1], state.getTurn());
    }

    private static State emptyBoard(Turn turn) {
        State state = SelfPlayRunner.createInitialState();
        for (Pawn[] row : state.getBoard()) Arrays.fill(row, Pawn.EMPTY);
        state.getBoard()[4][4] = Pawn.THRONE;
        state.setTurn(turn);
        return state;
    }

    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
