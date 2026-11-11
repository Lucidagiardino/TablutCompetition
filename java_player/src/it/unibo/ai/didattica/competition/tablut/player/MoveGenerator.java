package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

public class MoveGenerator {

    // All 16 citadel cells (black camps) — stored as "row*9+col" for fast lookup
    private static final Set<Integer> CITADELS = new HashSet<>();
    // Citadel groups: each int[] is {row, col}
    private static final int[][] CITADEL_CELLS = {
        // top group
        {0,3},{0,4},{0,5},{1,4},
        // bottom group
        {8,3},{8,4},{8,5},{7,4},
        // left group
        {3,0},{4,0},{5,0},{4,1},
        // right group
        {3,8},{4,8},{5,8},{4,7}
    };

    static {
        for (int[] c : CITADEL_CELLS) {
            CITADELS.add(c[0] * 9 + c[1]);
        }
    }

    public static boolean isCitadel(int row, int col) {
        return CITADELS.contains(row * 9 + col);
    }

    public static boolean isEscape(int row, int col) {
        // Escape tiles: border cells that are NOT citadels and NOT corners
        if (row != 0 && row != 8 && col != 0 && col != 8) return false;
        if ((row == 0 || row == 8) && (col == 0 || col == 8)) return false; // corners
        return !isCitadel(row, col);
    }

    /**
     * Generates all geometrically plausible moves for the current player.
     * Some returned moves may still be invalid (e.g., camp re-entry); those are
     * filtered via try/catch on checkMove in AlphaBeta.
     */
    public static List<Action> generateMoves(State state) {
        List<Action> moves = new ArrayList<>();
        Pawn[][] board = state.getBoard();
        Turn turn = state.getTurn();

        for (int r = 0; r < 9; r++) {
            for (int c = 0; c < 9; c++) {
                Pawn p = board[r][c];
                if (!isMyPiece(p, turn)) continue;

                boolean startInCitadel = isCitadel(r, c);
                String from = state.getBox(r, c);

                // Slide in 4 directions: up, down, left, right
                int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
                for (int[] dir : dirs) {
                    for (int dist = 1; dist < 9; dist++) {
                        int nr = r + dir[0] * dist;
                        int nc = c + dir[1] * dist;

                        if (nr < 0 || nr >= 9 || nc < 0 || nc >= 9) break;

                        Pawn target = board[nr][nc];

                        // Can't land on a non-empty cell (throne counts as blocked unless passing)
                        if (target != Pawn.EMPTY && target != Pawn.THRONE) break;

                        // Can't pass through or land on throne
                        if (nr == 4 && nc == 4) break;

                        // Can't pass through or land in a citadel unless we started in one
                        boolean destIsCitadel = isCitadel(nr, nc);
                        if (destIsCitadel && !startInCitadel) break;

                        // Can't land in a citadel even if we started in one (once you leave you can't re-enter)
                        // The engine enforces this via exception; we still generate and let checkMove filter

                        try {
                            moves.add(new Action(from, state.getBox(nr, nc), turn));
                        } catch (IOException e) {
                            // shouldn't happen with valid coordinates
                        }
                    }
                }
            }
        }
        return moves;
    }

    private static boolean isMyPiece(Pawn p, Turn turn) {
        if (turn == Turn.WHITE) return p == Pawn.WHITE || p == Pawn.KING;
        if (turn == Turn.BLACK) return p == Pawn.BLACK;
        return false;
    }
}
