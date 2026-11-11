package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.Game;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.util.List;

public class AlphaBeta {

    private static final int MAX_DEPTH = 20;

    private final Game rules;
    private final long timeLimitMs;
    private long startTime;
    private boolean timedOut;

    public AlphaBeta(Game rules, int timeLimitSeconds) {
        this.rules = rules;
        this.timeLimitMs = timeLimitSeconds * 1000L;
    }

    /**
     * Returns the best action found within the time limit using iterative deepening.
     */
    public Action bestMove(State state, Turn myTurn) {
        startTime = System.currentTimeMillis();
        timedOut = false;

        // Fallback: first legal move found
        Action bestAction = firstLegalMove(state);
        if (bestAction == null) return null;

        for (int depth = 1; depth <= MAX_DEPTH; depth++) {
            if (elapsed() >= timeLimitMs) break;

            SearchResult result = alphaBeta(state.clone(), depth, Heuristic.LOSE_SCORE - 1,
                                            Heuristic.WIN_SCORE + 1, myTurn, myTurn);
            if (!timedOut && result.action != null) {
                bestAction = result.action;
            }
            if (timedOut) break;

            // If we found a forced win, no need to search deeper
            if (result.score >= Heuristic.WIN_SCORE) break;
        }
        return bestAction;
    }

    private SearchResult alphaBeta(State state, int depth, int alpha, int beta,
                                   Turn currentTurn, Turn myTurn) {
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
        orderMoves(moves, state, myTurn);

        Action bestAction = null;
        boolean maximizing = (t == myTurn);

        for (Action action : moves) {
            if (timedOut) break;

            State child;
            try {
                child = rules.checkMove(state.clone(), action);
            } catch (Exception e) {
                continue; // illegal move
            }

            SearchResult childResult = alphaBeta(child, depth - 1, alpha, beta,
                                                 child.getTurn(), myTurn);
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

        int returnScore = maximizing ? alpha : beta;
        return new SearchResult(bestAction, returnScore);
    }

    /** Simple move ordering: king moves toward escape first (white), captures first (black). */
    private void orderMoves(List<Action> moves, State state, Turn myTurn) {
        Pawn[][] board = state.getBoard();
        moves.sort((a, b) -> movePriority(b, board, myTurn) - movePriority(a, board, myTurn));
    }

    private int movePriority(Action action, Pawn[][] board, Turn myTurn) {
        int toRow = action.getRowTo();
        int toCol = action.getColumnTo();

        // Highest priority: king reaching an escape
        if (board[action.getRowFrom()][action.getColumnFrom()] == State.Pawn.KING
                && MoveGenerator.isEscape(toRow, toCol)) {
            return 1000;
        }
        // High priority: landing on border (potential escape / threatening)
        if (toRow == 0 || toRow == 8 || toCol == 0 || toCol == 8) return 100;
        // Medium: moves toward center for black
        if (myTurn == Turn.BLACK) {
            int distToCenter = Math.abs(toRow - 4) + Math.abs(toCol - 4);
            return 50 - distToCenter;
        }
        return 0;
    }

    private Action firstLegalMove(State state) {
        for (Action a : MoveGenerator.generateMoves(state)) {
            try {
                rules.checkMove(state.clone(), a);
                return a;
            } catch (Exception e) {
                // skip
            }
        }
        return null;
    }

    private long elapsed() {
        return System.currentTimeMillis() - startTime;
    }

    // ── Inner types ───────────────────────────────────────────────────────────

    private static class SearchResult {
        final Action action;
        final int score;
        SearchResult(Action action, int score) {
            this.action = action;
            this.score = score;
        }
    }

}
