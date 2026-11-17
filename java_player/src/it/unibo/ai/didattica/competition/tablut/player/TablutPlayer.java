package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.client.TablutClient;
import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.Game;
import it.unibo.ai.didattica.competition.tablut.domain.GameAshtonTablut;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.io.IOException;
import java.net.UnknownHostException;
import java.util.List;

public class TablutPlayer extends TablutClient {

    private static final String PLAYER_NAME = "DeepBoard";

    private final Game rules;
    private final AlphaBeta search;
    private final MCTS neuralSearch;
    private final long neuralTimeMs;

    public TablutPlayer(String role, String name, int timeout, String serverIp)
            throws UnknownHostException, IOException {
        this(role, name, timeout, serverIp, null);
    }

    public TablutPlayer(String role, String name, int timeout, String serverIp, String modelPath)
            throws UnknownHostException, IOException {
        super(role, name, timeout, serverIp);
        // rules is kept only for the final per-move validation before write()
        this.rules  = new GameAshtonTablut(99, 0, "logs", "white", "black");
        this.search = new AlphaBeta(Math.max(1, timeout - 5));
        this.neuralSearch = modelPath == null ? null : new MCTS(new NeuralNet(modelPath));
        this.neuralTimeMs = Math.max(1, timeout - 5) * 1000L;
    }

    @Override
    public void run() {
        try {
            declareName();
        } catch (Exception e) {
            System.err.println("Failed to declare name: " + e.getMessage());
            System.exit(1);
        }

        RepetitionHistory history = RepetitionHistory.EMPTY;
        boolean initialState = true;
        while (true) {
            try {
                read();
            } catch (Exception e) {
                System.err.println("Failed to read state: " + e.getMessage());
                System.exit(1);
            }

            State state = getCurrentState();
            Turn t = state.getTurn();

            if (t == Turn.WHITEWIN || t == Turn.BLACKWIN || t == Turn.DRAW) {
                System.out.println("Game over: " + t);
                System.exit(0);
            }

            // Both sides receive the initial board, then every accepted position.
            if (neuralSearch != null && !initialState) history = history.afterMove(state);
            initialState = false;

            if (t == getPlayer()) {
                System.out.println("My turn (" + t + "), searching...");
                Action action = neuralSearch == null ? search.bestMove(state, getPlayer())
                        : neuralSearch.search(state, neuralTimeMs, Integer.MAX_VALUE, history).bestAction;

                if (action == null) {
                    System.err.println("No legal moves found — no action to send!");
                    System.exit(1);
                }

                // Validate before sending: an illegal move immediately disqualifies us
                action = validateOrFallback(action, state);
                if (action == null) {
                    System.err.println("No valid move could be found!");
                    System.exit(1);
                }

                System.out.println("Playing: " + action.getFrom() + " -> " + action.getTo());
                try {
                    write(action);
                } catch (Exception e) {
                    System.err.println("Failed to send action: " + e.getMessage());
                    System.exit(1);
                }
            }
        }
    }

    /**
     * Verifies the chosen action via the official rules engine.
     * If it fails, scans all generated moves and returns the first one that is legal.
     * Returns null only if no legal move exists at all.
     */
    private Action validateOrFallback(Action chosen, State state) {
        if (isLegal(chosen, state)) return chosen;

        System.err.println("WARNING: chosen move " + chosen.getFrom()
                + " -> " + chosen.getTo() + " failed validation; using fallback");
        for (Action candidate : MoveGenerator.generateMoves(state)) {
            if (isLegal(candidate, state)) return candidate;
        }
        return null;
    }

    private boolean isLegal(Action action, State state) {
        try {
            rules.checkMove(state.clone(), action);
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    public static void main(String[] args) {
        if (args.length < 3) {
            System.err.println("Usage: TablutPlayer <WHITE|BLACK> <timeout_seconds> <server_ip> [model.onnx]");
            System.exit(1);
        }

        String role    = args[0].toUpperCase();
        int    timeout = Integer.parseInt(args[1]);
        String ip      = args[2];

        try {
            new TablutPlayer(role, PLAYER_NAME, timeout, ip,
                    args.length >= 4 ? args[3] : null).run();
        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            System.exit(1);
        }
    }
}
