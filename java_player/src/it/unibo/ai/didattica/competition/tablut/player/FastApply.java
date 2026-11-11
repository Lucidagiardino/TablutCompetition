package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

/**
 * Applies a Tablut move to a cloned state with zero file I/O.
 * Used exclusively inside the alpha-beta search tree.
 * Final moves sent to the server are separately validated by GameAshtonTablut.
 */
public class FastApply {

    /**
     * Returns a new state representing the board after the given action is applied.
     * Assumes the action is geometrically legal (produced by MoveGenerator).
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

        // White wins immediately when king reaches any escape cell
        if (mover == Pawn.KING && MoveGenerator.isEscape(tr, tc)) {
            next.setTurn(Turn.WHITEWIN);
            return next;
        }

        Turn movingTurn = state.getTurn();

        if (movingTurn == Turn.WHITE) {
            captureByWhite(board, tr, tc);
        } else {
            captureByBlack(board, tr, tc);
            if (isKingCaptured(board)) {
                next.setTurn(Turn.BLACKWIN);
                return next;
            }
        }

        next.setTurn(movingTurn == Turn.WHITE ? Turn.BLACK : Turn.WHITE);
        return next;
    }

    // ── Capture logic ─────────────────────────────────────────────────────────

    private static void captureByWhite(Pawn[][] board, int tr, int tc) {
        int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int[] d : dirs) {
            int mr = tr + d[0], mc = tc + d[1]; // candidate captured piece
            int ar = tr + d[0]*2, ac = tc + d[1]*2; // anvil position
            if (!inBounds(mr, mc) || board[mr][mc] != Pawn.BLACK) continue;
            if (isWhiteAnvil(board, ar, ac)) board[mr][mc] = Pawn.EMPTY;
        }
    }

    private static void captureByBlack(Pawn[][] board, int tr, int tc) {
        // Capture adjacent white soldiers (not king — king is handled via isKingCaptured)
        int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int[] d : dirs) {
            int mr = tr + d[0], mc = tc + d[1];
            int ar = tr + d[0]*2, ac = tc + d[1]*2;
            if (!inBounds(mr, mc) || board[mr][mc] != Pawn.WHITE) continue;
            if (isBlackAnvil(board, ar, ac)) board[mr][mc] = Pawn.EMPTY;
        }
    }

    // ── King capture check ────────────────────────────────────────────────────

    static boolean isKingCaptured(Pawn[][] board) {
        int[] king = findKing(board);
        if (king == null) return true;

        int kr = king[0], kc = king[1];

        // On throne: needs all 4 sides to be black
        if (kr == 4 && kc == 4) {
            return board[3][4] == Pawn.BLACK && board[5][4] == Pawn.BLACK
                && board[4][3] == Pawn.BLACK && board[4][5] == Pawn.BLACK;
        }

        // Adjacent to throne: needs the 3 non-throne sides to be black
        if (isAdjacentToThrone(kr, kc)) {
            int surrounded = 0;
            int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
            for (int[] d : dirs) {
                int nr = kr + d[0], nc = kc + d[1];
                if (nr == 4 && nc == 4) continue; // skip the throne
                if (inBounds(nr, nc) && board[nr][nc] == Pawn.BLACK) surrounded++;
            }
            return surrounded == 3;
        }

        // Elsewhere: standard custodian — opposite pair of (black or citadel)
        boolean horizontal = isBlackOrCitadel(board, kr, kc - 1)
                          && isBlackOrCitadel(board, kr, kc + 1);
        boolean vertical   = isBlackOrCitadel(board, kr - 1, kc)
                          && isBlackOrCitadel(board, kr + 1, kc);
        return horizontal || vertical;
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
        // King on throne counts as an anvil (engine treats e5 as a special anvil position)
        if (r == 4 && c == 4 && p == Pawn.KING) return true;
        return p == Pawn.BLACK || p == Pawn.THRONE || MoveGenerator.isCitadel(r, c);
    }

    private static boolean isBlackOrCitadel(Pawn[][] board, int r, int c) {
        if (!inBounds(r, c)) return false;
        return board[r][c] == Pawn.BLACK || MoveGenerator.isCitadel(r, c);
    }

    // ── Utilities ─────────────────────────────────────────────────────────────

    static int[] findKing(Pawn[][] board) {
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++)
                if (board[r][c] == Pawn.KING) return new int[]{r, c};
        return null;
    }

    private static boolean isAdjacentToThrone(int r, int c) {
        return (r == 3 && c == 4) || (r == 5 && c == 4)
            || (r == 4 && c == 3) || (r == 4 && c == 5);
    }

    static boolean inBounds(int r, int c) {
        return r >= 0 && r < 9 && c >= 0 && c < 9;
    }
}
