package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.io.IOException;

public class StateEncoder {

    public static final int TENSOR_SIZE  = 405;  // 5 planes × 81 cells
    public static final int NUM_ACTIONS  = 2592; // 81 cells × 32 (4 dirs × 8 max dist)

    // Plane layout (each plane is 81 floats, row-major)
    private static final int PLANE_WHITE    = 0;
    private static final int PLANE_BLACK    = 1;
    private static final int PLANE_KING     = 2;
    private static final int PLANE_TURN     = 3; // 1.0 = white to move, 0.0 = black
    private static final int PLANE_CITADELS = 4; // static — same every game

    // Precomputed once: citadel positions never change
    private static final float[] CITADEL_PLANE = new float[81];
    static {
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++)
                if (MoveGenerator.isCitadel(r, c))
                    CITADEL_PLANE[r * 9 + c] = 1.0f;
    }

    /** Board → flat float[405] tensor. Pure encoding — no move generation. */
    public static float[] encode(State state) {
        float[] t = new float[TENSOR_SIZE];
        Pawn[][] board = state.getBoard();
        float turnVal = state.getTurn() == Turn.WHITE ? 1.0f : 0.0f;

        for (int r = 0; r < 9; r++) {
            for (int c = 0; c < 9; c++) {
                int idx = r * 9 + c;
                Pawn p = board[r][c];
                if      (p == Pawn.WHITE) t[PLANE_WHITE    * 81 + idx] = 1.0f;
                else if (p == Pawn.BLACK) t[PLANE_BLACK    * 81 + idx] = 1.0f;
                else if (p == Pawn.KING)  t[PLANE_KING     * 81 + idx] = 1.0f;
                t[PLANE_TURN     * 81 + idx] = turnVal;
                t[PLANE_CITADELS * 81 + idx] = CITADEL_PLANE[idx];
            }
        }
        return t;
    }

    /**
     * Action → int index in [0, 2591].
     * Encoding: fromCell*32 + direction*8 + (distance-1)
     * Directions: 0=up(-row), 1=down(+row), 2=left(-col), 3=right(+col)
     */
    public static int encodeAction(Action a) {
        int fromCell = a.getRowFrom() * 9 + a.getColumnFrom();
        int dr = a.getRowTo()    - a.getRowFrom();
        int dc = a.getColumnTo() - a.getColumnFrom();
        int dir, dist;
        if      (dr < 0) { dir = 0; dist = -dr; }
        else if (dr > 0) { dir = 1; dist =  dr; }
        else if (dc < 0) { dir = 2; dist = -dc; }
        else             { dir = 3; dist =  dc; }
        return fromCell * 32 + dir * 8 + (dist - 1);
    }

    /** int index → Action. Requires a live State to call getBox(). */
    public static Action decodeAction(int idx, State state) throws IOException {
        int fromCell  = idx / 32;
        int remainder = idx % 32;
        int dir  = remainder / 8;
        int dist = (remainder % 8) + 1;
        int fr = fromCell / 9, fc = fromCell % 9;
        int tr, tc;
        switch (dir) {
            case 0: tr = fr - dist; tc = fc;        break;
            case 1: tr = fr + dist; tc = fc;        break;
            case 2: tr = fr;        tc = fc - dist; break;
            default: tr = fr;       tc = fc + dist; break;
        }
        return new Action(state.getBox(fr, fc), state.getBox(tr, tc), state.getTurn());
    }
}
