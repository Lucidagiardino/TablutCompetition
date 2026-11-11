package it.unibo.ai.didattica.competition.tablut.player;

import it.unibo.ai.didattica.competition.tablut.client.TablutClient;
import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.Game;
import it.unibo.ai.didattica.competition.tablut.domain.GameAshtonTablut;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.io.IOException;
import java.net.UnknownHostException;

public class TablutPlayer extends TablutClient {

    private static final String PLAYER_NAME = "GalaxiBlack"; // shown in tournament bracket

    private final AlphaBeta search;

    public TablutPlayer(String role, String name, int timeout, String serverIp)
            throws UnknownHostException, IOException {
        super(role, name, timeout, serverIp);
        Game rules = new GameAshtonTablut(99, 0, "logs", "white", "black");
        // Keep 5 seconds as safety buffer before server timeout
        this.search = new AlphaBeta(rules, Math.max(1, timeout - 5));
    }

    @Override
    public void run() {
        try {
            declareName();
        } catch (Exception e) {
            System.err.println("Failed to declare name: " + e.getMessage());
            System.exit(1);
        }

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

            if (t == getPlayer()) {
                System.out.println("My turn (" + t + "), searching...");
                Action action = search.bestMove(state, getPlayer());

                if (action == null) {
                    System.err.println("No legal moves found!");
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

    public static void main(String[] args) {
        if (args.length < 3) {
            System.err.println("Usage: TablutPlayer <WHITE|BLACK> <timeout_seconds> <server_ip>");
            System.exit(1);
        }

        String role    = args[0].toUpperCase();
        int    timeout = Integer.parseInt(args[1]);
        String ip      = args[2];

        try {
            new TablutPlayer(role, PLAYER_NAME, timeout, ip).run();
        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            System.exit(1);
        }
    }
}
