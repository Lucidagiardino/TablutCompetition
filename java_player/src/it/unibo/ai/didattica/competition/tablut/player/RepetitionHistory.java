package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

/**
 * Immutable history for the default Ashton referee: draw on the first recurrence
 * of a board and turn after the last capture, with no limit on the history.
 */
final class RepetitionHistory {
    // The referee caches positions after moves, not the initial board.
    static final RepetitionHistory EMPTY = new RepetitionHistory("", -1, null, false);

    private final String position;
    private final int pieces;
    private final RepetitionHistory previous;
    private final boolean draw;

    private RepetitionHistory(String position, int pieces, RepetitionHistory previous, boolean draw) {
        this.position = position;
        this.pieces = pieces;
        this.previous = previous;
        this.draw = draw;
    }

    /** Record a completed move without changing the state or any other search branch. */
    RepetitionHistory afterMove(State state) {
        Turn turn = state.getTurn();
        if (turn != Turn.WHITE && turn != Turn.BLACK) return EMPTY;

        StringBuilder key = new StringBuilder(82);
        int pieceCount = 0;
        for (Pawn[] row : state.getBoard()) {
            for (Pawn pawn : row) {
                key.append((char) ('A' + pawn.ordinal()));
                if (pawn == Pawn.WHITE || pawn == Pawn.BLACK || pawn == Pawn.KING) pieceCount++;
            }
        }
        key.append(turn == Turn.WHITE ? 'W' : 'B');
        String positionKey = key.toString();

        // A capture clears the old history, but the post-capture position is cached.
        RepetitionHistory prior = pieceCount == pieces ? this : null;
        for (RepetitionHistory entry = prior; entry != null; entry = entry.previous) {
            if (positionKey.equals(entry.position))
                return new RepetitionHistory(positionKey, pieceCount, prior, true);
        }
        return new RepetitionHistory(positionKey, pieceCount, prior, false);
    }

    boolean isDraw() {
        return draw;
    }
}
