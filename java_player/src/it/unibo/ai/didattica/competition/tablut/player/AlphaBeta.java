package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.util.List;

public class AlphaBeta {

    private static final int MAX_DEPTH = 20;

    private final long timeLimitMs;
    private long startTime;
    private boolean timedOut;

    public AlphaBeta(int timeLimitSeconds) {
        this.timeLimitMs = timeLimitSeconds * 1000L;
    }

    /** Millisecond budget for evaluation against other search algorithms. */
    public AlphaBeta(long timeLimitMs) {
        if (timeLimitMs < 1) throw new IllegalArgumentException("Time budget must be positive");
        this.timeLimitMs = timeLimitMs;
    }

    /**
     * Returns the best action found within the time limit using iterative deepening.
     * Always returns a non-null action if any move exists.
     */
    public Action bestMove(State state, Turn myTurn) {
        startTime = System.currentTimeMillis();
        timedOut = false;

        List<Action> rootMoves = MoveGenerator.generateMoves(state);
        if (rootMoves.isEmpty()) return null;

        Action bestAction = rootMoves.get(0); // fallback: first generated move

        for (int depth = 1; depth <= MAX_DEPTH; depth++) {
            if (elapsed() >= timeLimitMs) break;

            SearchResult result = alphaBeta(state, depth,
                                            Heuristic.LOSE_SCORE - 1,
                                            Heuristic.WIN_SCORE + 1,
                                            myTurn);
            if (!timedOut && result.action != null) {
                bestAction = result.action;
                System.out.println("Depth " + depth + " -> " + bestAction.getFrom()
                        + " " + bestAction.getTo() + " (score=" + result.score + ")");
            }
            if (timedOut) break;
            if (result.score >= Heuristic.WIN_SCORE) break; // forced win found
        }
        return bestAction;
    }

    private SearchResult alphaBeta(State state, int depth, int alpha, int beta, Turn myTurn) {
        if (elapsed() >= timeLimitMs) {
            timedOut = true;
            return new SearchResult(null, Heuristic.evaluate(state, myTurn));
        }

        Turn t = state.getTurn();
        if (t == Turn.WHITEWIN || t == Turn.BLACKWIN || t == Turn.DRAW) {
            return new SearchResult(null, Heuristic.evaluate(state, myTurn));
        }
        if (depth == 0) {
            return new SearchResult(null, Heuristic.evaluate(state, myTurn));
        }

        List<Action> moves = MoveGenerator.generateMoves(state);
        if (moves.isEmpty())
            return new SearchResult(null, t == myTurn ? Heuristic.LOSE_SCORE : Heuristic.WIN_SCORE);
        orderMoves(moves, state, myTurn);

        Action bestAction = null;
        boolean maximizing = (t == myTurn);

        for (Action action : moves) {
            if (timedOut) break;

            State child = FastApply.apply(state, action);

            SearchResult childResult = alphaBeta(child, depth - 1, alpha, beta, myTurn);
            int score = childResult.score;

            if (maximizing) {
                if (score > alpha) {
                    alpha = score;
                    bestAction = action;
                }
                if (alpha >= beta) break;
            } else {
                if (score < beta) {
                    beta = score;
                    bestAction = action;
                }
                if (beta <= alpha) break;
            }
        }

        return new SearchResult(bestAction, maximizing ? alpha : beta);
    }

    private void orderMoves(List<Action> moves, State state, Turn myTurn) {
        Pawn[][] board = state.getBoard();
        moves.sort((a, b) -> movePriority(b, board, myTurn) - movePriority(a, board, myTurn));
    }

    private int movePriority(Action action, Pawn[][] board, Turn myTurn) {
        int toRow = action.getRowTo();
        int toCol = action.getColumnTo();

        if (board[action.getRowFrom()][action.getColumnFrom()] == Pawn.KING
                && MoveGenerator.isEscape(toRow, toCol)) return 1000;
        if (toRow == 0 || toRow == 8 || toCol == 0 || toCol == 8) return 100;
        if (myTurn == Turn.BLACK) {
            return 50 - (Math.abs(toRow - 4) + Math.abs(toCol - 4));
        }
        return 0;
    }

    private long elapsed() {
        return System.currentTimeMillis() - startTime;
    }

    private static class SearchResult {
        final Action action;
        final int score;
        SearchResult(Action action, int score) { this.action = action; this.score = score; }
    }
}
