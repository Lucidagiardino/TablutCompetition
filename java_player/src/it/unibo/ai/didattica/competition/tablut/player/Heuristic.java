package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

public class Heuristic {

    // Terminal scores (large but not Integer.MAX_VALUE to avoid overflow in negamax)
    public static final int WIN_SCORE  =  1_000_000;
    public static final int LOSE_SCORE = -1_000_000;

    /**
     * Evaluates the board from myTurn's perspective.
     * Positive = good for myTurn.
     */
    public static int evaluate(State state, Turn myTurn) {
        Turn t = state.getTurn();
        // Terminal
        if (t == Turn.WHITEWIN) return myTurn == Turn.WHITE ?  WIN_SCORE : LOSE_SCORE;
        if (t == Turn.BLACKWIN) return myTurn == Turn.BLACK ?  WIN_SCORE : LOSE_SCORE;
        if (t == Turn.DRAW)     return 0;

        int whiteScore = evaluateForWhite(state);
        int blackScore = evaluateForBlack(state);

        return myTurn == Turn.WHITE ? whiteScore - blackScore
                                    : blackScore - whiteScore;
    }

    private static int evaluateForWhite(State state) {
        Pawn[][] board = state.getBoard();
        int score = 0;

        int[] kingPos = findKing(board);
        if (kingPos == null) return LOSE_SCORE; // king captured

        int kingRow = kingPos[0];
        int kingCol = kingPos[1];

        // White soldiers alive (each is defensive value)
        score += state.getNumberOf(Pawn.WHITE) * 10;

        // King distance to nearest escape — fewer steps is better
        int minDist = kingDistanceToEscape(board, kingRow, kingCol);
        score -= minDist * 15;

        // Open escape routes: how many escape border cells are reachable by king in one rook move
        score += openEscapeRoutes(board, kingRow, kingCol) * 40;

        // Black pieces adjacent to king — dangerous
        score -= blackAdjacentToKing(board, kingRow, kingCol) * 25;

        return score;
    }

    private static int evaluateForBlack(State state) {
        Pawn[][] board = state.getBoard();
        int score = 0;

        int[] kingPos = findKing(board);
        if (kingPos == null) return WIN_SCORE; // king captured = black wins

        int kingRow = kingPos[0];
        int kingCol = kingPos[1];

        // Black soldiers alive
        score += state.getNumberOf(Pawn.BLACK) * 5;

        // Black pieces adjacent to king
        score += blackAdjacentToKing(board, kingRow, kingCol) * 20;

        // Escape routes blocked by black
        score += escapesBlocked(board, kingRow, kingCol) * 30;

        // King mobility: fewer available king moves = better for black
        score -= kingMobility(board, kingRow, kingCol) * 8;

        return score;
    }

    // ── Helpers ──────────────────────────────────────────────────────────────

    static int[] findKing(Pawn[][] board) {
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++)
                if (board[r][c] == Pawn.KING)
                    return new int[]{r, c};
        return null;
    }

    private static int kingDistanceToEscape(Pawn[][] board, int kr, int kc) {
        int minDist = Integer.MAX_VALUE;
        // Check all 4 directions: how far until we hit the border or a blocker
        int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int[] dir : dirs) {
            for (int dist = 1; dist < 9; dist++) {
                int nr = kr + dir[0] * dist;
                int nc = kc + dir[1] * dist;
                if (nr < 0 || nr >= 9 || nc < 0 || nc >= 9) {
                    // hit border — the last valid cell is the escape (if on border)
                    minDist = Math.min(minDist, dist - 1 + 1); // dist steps to border
                    break;
                }
                Pawn p = board[nr][nc];
                if (p != Pawn.EMPTY && p != Pawn.THRONE) break; // blocked
                if (MoveGenerator.isEscape(nr, nc)) {
                    minDist = Math.min(minDist, dist);
                    break;
                }
            }
        }
        return minDist == Integer.MAX_VALUE ? 8 : minDist;
    }

    private static int openEscapeRoutes(Pawn[][] board, int kr, int kc) {
        int count = 0;
        int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int[] dir : dirs) {
            for (int dist = 1; dist < 9; dist++) {
                int nr = kr + dir[0] * dist;
                int nc = kc + dir[1] * dist;
                if (nr < 0 || nr >= 9 || nc < 0 || nc >= 9) break;
                Pawn p = board[nr][nc];
                if (p != Pawn.EMPTY && p != Pawn.THRONE) break;
                if (MoveGenerator.isEscape(nr, nc)) { count++; break; }
            }
        }
        return count;
    }

    private static int blackAdjacentToKing(Pawn[][] board, int kr, int kc) {
        int count = 0;
        int[][] adj = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int[] d : adj) {
            int r = kr + d[0], c = kc + d[1];
            if (r >= 0 && r < 9 && c >= 0 && c < 9 && board[r][c] == Pawn.BLACK)
                count++;
        }
        return count;
    }

    private static int escapesBlocked(Pawn[][] board, int kr, int kc) {
        // Count directions where a black piece (or citadel) blocks the king's path to the border
        int count = 0;
        int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int[] dir : dirs) {
            boolean blocked = false;
            for (int dist = 1; dist < 9; dist++) {
                int nr = kr + dir[0] * dist;
                int nc = kc + dir[1] * dist;
                if (nr < 0 || nr >= 9 || nc < 0 || nc >= 9) break;
                Pawn p = board[nr][nc];
                if (p == Pawn.BLACK || MoveGenerator.isCitadel(nr, nc)) {
                    blocked = true;
                    break;
                }
                if (p != Pawn.EMPTY && p != Pawn.THRONE) break;
            }
            if (blocked) count++;
        }
        return count;
    }

    private static int kingMobility(Pawn[][] board, int kr, int kc) {
        int count = 0;
        int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int[] dir : dirs) {
            for (int dist = 1; dist < 9; dist++) {
                int nr = kr + dir[0] * dist;
                int nc = kc + dir[1] * dist;
                if (nr < 0 || nr >= 9 || nc < 0 || nc >= 9) break;
                Pawn p = board[nr][nc];
                if (p == Pawn.EMPTY) { count++; }
                else { break; }
            }
        }
        return count;
    }
}
