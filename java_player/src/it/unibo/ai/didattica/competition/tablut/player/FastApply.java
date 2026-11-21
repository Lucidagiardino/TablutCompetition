package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

/**
 * Applies a generated legal Ashton Tablut move to a cloned state without I/O.
 * Repetition is tracked separately from the board transition.
 */
public class FastApply {
    private static final int[][] DIRECTIONS = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};

    /**
     * Returns a new state representing the board after the given action is applied.
     * Assumes the action is legal (produced by MoveGenerator).
     */
    public static State apply(State state, Action action) {
        State next = state.clone();
        Pawn[][] board = next.getBoard();

        int fr = action.getRowFrom(), fc = action.getColumnFrom();
        int tr = action.getRowTo(),   tc = action.getColumnTo();

        Pawn mover = board[fr][fc];

        // Vacate source: throne cell stays THRONE when king leaves it
        board[fr][fc] = (fr == 4 && fc == 4) ? Pawn.THRONE : Pawn.EMPTY;
        board[tr][tc] = mover;

        Turn movingTurn = state.getTurn();

        if (movingTurn == Turn.WHITE) {
            captureByWhite(board, tr, tc);
            // The referee removes captured soldiers even on the winning move.
            if (mover == Pawn.KING && isBorder(tr, tc)) {
                next.setTurn(Turn.WHITEWIN);
                return next;
            }
        } else {
            captureByBlack(board, tr, tc);
            if (capturesKing(board, tr, tc)) {
                next.setTurn(Turn.BLACKWIN);
                return next;
            }
        }

        next.setTurn(movingTurn == Turn.WHITE ? Turn.BLACK : Turn.WHITE);
        return next;
    }

    // ── Capture logic ─────────────────────────────────────────────────────────

    private static void captureByWhite(Pawn[][] board, int tr, int tc) {
        for (int[] d : DIRECTIONS) {
            int mr = tr + d[0], mc = tc + d[1]; // candidate captured piece
            int ar = tr + d[0]*2, ac = tc + d[1]*2; // anvil position
            if (!inBounds(mr, mc) || board[mr][mc] != Pawn.BLACK) continue;
            if (isWhiteAnvil(board, ar, ac)) board[mr][mc] = Pawn.EMPTY;
        }
    }

    private static void captureByBlack(Pawn[][] board, int tr, int tc) {
        for (int[] d : DIRECTIONS) {
            int mr = tr + d[0], mc = tc + d[1];
            int ar = tr + d[0]*2, ac = tc + d[1]*2;
            if (!inBounds(mr, mc) || board[mr][mc] != Pawn.WHITE) continue;
            if (isBlackAnvil(board, ar, ac)) board[mr][mc] = Pawn.EMPTY;
        }
    }

    // ── King capture check ────────────────────────────────────────────────────

    private static boolean capturesKing(Pawn[][] board, int tr, int tc) {
        // Only the moved Black pawn can make the capture. A king can move
        // between enemies on White's turn without being captured immediately.
        for (int[] d : DIRECTIONS) {
            int kr = tr + d[0], kc = tc + d[1];
            int ar = kr + d[0], ac = kc + d[1];
            if (!inBounds(ar, ac) || board[kr][kc] != Pawn.KING) continue;
            boolean byThrone = Math.abs(kr - 4) + Math.abs(kc - 4) == 1;
            if ((kr == 4 && kc == 4) || byThrone) {
                boolean surrounded = true;
                for (int[] neighbor : DIRECTIONS) {
                    int r = kr + neighbor[0], c = kc + neighbor[1];
                    if (byThrone && r == 4 && c == 4) continue;
                    if (board[r][c] != Pawn.BLACK) {
                        surrounded = false;
                        break;
                    }
                }
                if (surrounded) return true;
            } else if (board[ar][ac] == Pawn.BLACK || MoveGenerator.isCitadel(ar, ac)) {
                return true;
            }
        }
        return false;
    }

    // ── Anvil predicates ──────────────────────────────────────────────────────

    private static boolean isWhiteAnvil(Pawn[][] board, int r, int c) {
        if (!inBounds(r, c)) return false;
        Pawn p = board[r][c];
        if (p == Pawn.WHITE || p == Pawn.KING || p == Pawn.THRONE) return true;
        if (!MoveGenerator.isCitadel(r, c)) return false;
        // The 4 center citadel cells are excluded as anvils per engine rules
        return !((r == 4 && c == 0) || (r == 4 && c == 8)
              || (r == 0 && c == 4) || (r == 8 && c == 4));
    }

    private static boolean isBlackAnvil(Pawn[][] board, int r, int c) {
        if (!inBounds(r, c)) return false;
        Pawn p = board[r][c];
        return (r == 4 && c == 4) || p == Pawn.BLACK || p == Pawn.THRONE
                || MoveGenerator.isCitadel(r, c);
    }

    // ── Utilities ─────────────────────────────────────────────────────────────

    static int[] findKing(Pawn[][] board) {
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++)
                if (board[r][c] == Pawn.KING) return new int[]{r, c};
        return null;
    }

    static boolean isBorder(int r, int c) {
        return r == 0 || r == 8 || c == 0 || c == 8;
    }

    static boolean inBounds(int r, int c) {
        return r >= 0 && r < 9 && c >= 0 && c < 9;
    }
}
