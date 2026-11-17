package it.unibo.ai.didattica.competition.tablut.player;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.GameAshtonTablut;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.Logger;

/** Head-to-head evaluation with the competition engine as the actual referee. */
public class EvaluationRunner {
    private static final Gson GSON = new Gson();
    private static final Logger GAME_LOG = Logger.getLogger("GameLog");
    private static final PrintStream QUIET = new PrintStream(OutputStream.nullOutputStream());

    interface Agent extends AutoCloseable {
        Action move(State state, RepetitionHistory history);
        default void close() {}
    }

    static final class Config {
        String candidate;
        String opponent;
        int games = 2;
        int simulations = 200;
        long timeMs = 0;
        long seed = 42;
        int openingPlies = 4;
        int maxPlies = 300;
        Path outputDir = Paths.get("evaluation_results");
    }

    public static void main(String[] args) throws Exception {
        Config config;
        try {
            config = parseArgs(args);
        } catch (IllegalArgumentException e) {
            System.err.println(e.getMessage());
            System.err.println("Usage: EvaluationRunner --candidate <model.onnx|bootstrap> "
                    + "--opponent <model.onnx|bootstrap|alphabeta> [--games N] "
                    + "[--simulations N | --time-ms N] [--seed N] "
                    + "[--opening-plies N] [--max-plies N] [--output-dir PATH]");
            System.exit(2);
            return;
        }
        run(config);
    }

    private static Config parseArgs(String[] args) {
        Map<String, String> values = new HashMap<>();
        Set<String> allowed = new HashSet<>(Arrays.asList("--candidate", "--opponent", "--games",
                "--simulations", "--time-ms", "--seed", "--opening-plies", "--max-plies",
                "--output-dir"));
        for (int i = 0; i < args.length; i += 2) {
            if (!allowed.contains(args[i]) || i + 1 >= args.length || values.containsKey(args[i]))
                throw new IllegalArgumentException("Unknown, repeated, or incomplete option: " + args[i]);
            values.put(args[i], args[i + 1]);
        }
        Config c = new Config();
        c.candidate = values.get("--candidate");
        c.opponent = values.get("--opponent");
        if (c.candidate == null || c.opponent == null)
            throw new IllegalArgumentException("Both --candidate and --opponent are required");
        if ("alphabeta".equals(c.candidate))
            throw new IllegalArgumentException("alphabeta is supported as opponent only");
        try {
            if (values.containsKey("--games")) c.games = Integer.parseInt(values.get("--games"));
            if (values.containsKey("--simulations")) c.simulations = Integer.parseInt(values.get("--simulations"));
            if (values.containsKey("--time-ms")) c.timeMs = Long.parseLong(values.get("--time-ms"));
            if (values.containsKey("--seed")) c.seed = Long.parseLong(values.get("--seed"));
            if (values.containsKey("--opening-plies")) c.openingPlies = Integer.parseInt(values.get("--opening-plies"));
            if (values.containsKey("--max-plies")) c.maxPlies = Integer.parseInt(values.get("--max-plies"));
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("Invalid numeric argument", e);
        }
        if (values.containsKey("--output-dir")) c.outputDir = Paths.get(values.get("--output-dir"));
        if (c.games < 1 || c.simulations < 2 || c.openingPlies < 0 || c.maxPlies < 1
                || c.openingPlies >= c.maxPlies)
            throw new IllegalArgumentException("Require games >= 1, simulations >= 2, "
                    + "and 0 <= opening-plies < max-plies");
        if (values.containsKey("--time-ms") && c.timeMs < 1)
            throw new IllegalArgumentException("--time-ms must be positive");
        if (values.containsKey("--time-ms") && values.containsKey("--simulations"))
            throw new IllegalArgumentException("Choose either --time-ms or --simulations, not both");
        if ("alphabeta".equals(c.opponent) && c.timeMs == 0)
            throw new IllegalArgumentException("Alpha-beta requires a shared --time-ms budget");
        return c;
    }

    private static Agent createAgent(String name, Config c) {
        if ("alphabeta".equals(name)) {
            AlphaBeta search = new AlphaBeta(c.timeMs);
            return (state, history) -> search.bestMove(state, state.getTurn());
        }
        final NeuralNet net = "bootstrap".equals(name) ? null : new NeuralNet(name);
        final MCTS search = net == null ? new MCTS() : new MCTS(net);
        return new Agent() {
            public Action move(State state, RepetitionHistory history) {
                return search.search(state, c.timeMs == 0 ? Long.MAX_VALUE : c.timeMs,
                        c.timeMs == 0 ? c.simulations : Integer.MAX_VALUE, history).bestAction;
            }
            public void close() { if (net != null) net.close(); }
        };
    }

    private static void run(Config c) throws Exception {
        Files.createDirectories(c.outputDir);
        Path output = reserveReport(c.outputDir);
        int wins = 0, losses = 0, draws = 0, unfinished = 0;
        Random seeds = new Random(c.seed);
        long pairSeed = 0;
        try (Agent candidate = createAgent(c.candidate, c);
             Agent opponent = createAgent(c.opponent, c);
             BufferedWriter writer = Files.newBufferedWriter(output, StandardCharsets.UTF_8,
                     StandardOpenOption.WRITE)) {
            for (int game = 0; game < c.games; game++) {
                if (game % 2 == 0) pairSeed = seeds.nextLong();
                Turn candidateColor = game % 2 == 0 ? Turn.WHITE : Turn.BLACK;
                JsonObject result = playGame(c, candidate, opponent, candidateColor, pairSeed, game + 1);
                String outcome = result.get("outcome").getAsString();
                if ("win".equals(outcome)) wins++;
                else if ("loss".equals(outcome)) losses++;
                else if ("draw".equals(outcome)) draws++;
                else unfinished++;
                writer.write(GSON.toJson(result));
                writer.newLine();
                writer.flush();
                System.out.printf("Game %d/%d: candidate %s, %s (%s)%n",
                        game + 1, c.games, candidateColor, outcome, result.get("reason").getAsString());
            }
            JsonObject summary = new JsonObject();
            summary.addProperty("type", "summary");
            summary.addProperty("candidate_wins", wins);
            summary.addProperty("candidate_losses", losses);
            summary.addProperty("draws", draws);
            summary.addProperty("unfinished", unfinished);
            writer.write(GSON.toJson(summary));
            writer.newLine();
        }
        System.out.printf("Candidate: %d wins, %d losses, %d draws, %d unfinished%n",
                wins, losses, draws, unfinished);
        System.out.println("Results: " + output);
    }

    static JsonObject playGame(Config c, Agent candidate, Agent opponent, Turn candidateColor,
                                       long seed, int gameNumber) {
        State state = SelfPlayRunner.createInitialState();
        RepetitionHistory history = RepetitionHistory.EMPTY;
        Set<Handler> before = new HashSet<>(Arrays.asList(GAME_LOG.getHandlers()));
        GameAshtonTablut rules = new GameAshtonTablut(state, 0, -1,
                c.outputDir.resolve("engine_logs").toString(), "white", "black");
        List<Handler> added = new ArrayList<>();
        for (Handler handler : GAME_LOG.getHandlers()) {
            if (!before.contains(handler)) {
                handler.setLevel(Level.OFF);
                added.add(handler);
            }
        }
        JsonArray opening = new JsonArray();
        JsonArray moveHistory = new JsonArray();
        String reason = "move_limit";
        String illegalMove = null;
        String illegalError = null;
        Turn winner = null;
        int plies = 0;
        Random random = new Random(seed);
        try {
            while (plies < c.maxPlies && !terminal(state.getTurn())) {
                Turn mover = state.getTurn();
                Action action;
                if (plies < c.openingPlies) {
                    List<Action> moves = new ArrayList<>(MoveGenerator.generateMoves(state));
                    java.util.Collections.shuffle(moves, random);
                    State next = null;
                    action = null;
                    // A failed legality check happens before engine state is modified.
                    for (Action move : moves) {
                        try {
                            next = checkedMove(rules, state, move);
                            action = move;
                            break;
                        } catch (Exception illegal) {
                            // Try another generated opening move.
                        }
                    }
                    if (action == null) {
                        reason = "no_legal_opening_move";
                        break;
                    }
                    opening.add(new com.google.gson.JsonPrimitive(action.getFrom() + "-" + action.getTo()));
                    state = next;
                } else {
                    Agent agent = mover == candidateColor ? candidate : opponent;
                    action = quietMove(agent, state, history);
                    if (action == null) {
                        reason = "no_move_forfeit";
                        winner = opposite(mover);
                        break;
                    }
                    try {
                        state = checkedMove(rules, state, action);
                    } catch (Exception illegal) {
                        reason = "illegal_move_forfeit";
                        illegalMove = action.getFrom() + "-" + action.getTo();
                        illegalError = illegal.getClass().getSimpleName();
                        winner = opposite(mover);
                        break;
                    }
                }
                JsonObject recordedMove = new JsonObject();
                recordedMove.addProperty("ply", plies + 1);
                recordedMove.addProperty("side", mover.toString());
                recordedMove.addProperty("from", action.getFrom());
                recordedMove.addProperty("to", action.getTo());
                recordedMove.addProperty("opening", plies < c.openingPlies);
                moveHistory.add(recordedMove);
                history = history.afterMove(state);
                plies++;
            }
            if (state.getTurn() == Turn.WHITEWIN) { winner = Turn.WHITE; reason = "white_win"; }
            else if (state.getTurn() == Turn.BLACKWIN) { winner = Turn.BLACK; reason = "black_win"; }
            else if (state.getTurn() == Turn.DRAW) reason = "engine_draw";
        } finally {
            for (Handler handler : added) {
                GAME_LOG.removeHandler(handler);
                handler.close();
            }
        }
        String outcome = winner == candidateColor ? "win"
                : winner != null ? "loss" : "engine_draw".equals(reason) ? "draw" : "unfinished";
        JsonObject result = new JsonObject();
        result.addProperty("type", "game");
        result.addProperty("game", gameNumber);
        result.addProperty("candidate", c.candidate);
        result.addProperty("opponent", c.opponent);
        result.addProperty("candidate_color", candidateColor.toString());
        result.addProperty("seed", seed);
        result.addProperty("run_seed", c.seed);
        result.addProperty("budget_type", c.timeMs == 0 ? "simulations" : "time_ms");
        result.addProperty("budget_per_move", c.timeMs == 0 ? c.simulations : c.timeMs);
        result.addProperty("opening_plies", c.openingPlies);
        result.addProperty("max_plies", c.maxPlies);
        result.addProperty("repeated_moves_allowed", 0);
        result.addProperty("draw_cache_size", -1);
        result.add("opening", opening);
        result.add("moves", moveHistory);
        result.addProperty("plies", plies);
        result.addProperty("outcome", outcome);
        result.addProperty("reason", reason);
        if (winner != null) result.addProperty("winner_color", winner.toString());
        if (illegalMove != null) {
            result.addProperty("illegal_move", illegalMove);
            result.addProperty("illegal_error", illegalError);
        }
        return result;
    }

    private static State checkedMove(GameAshtonTablut rules, State state, Action action) throws Exception {
        PrintStream original = System.out;
        try {
            System.setOut(QUIET);
            return rules.checkMove(state.clone(), action);
        } finally {
            System.setOut(original);
        }
    }

    private static Action quietMove(Agent agent, State state, RepetitionHistory history) {
        PrintStream original = System.out;
        try {
            System.setOut(QUIET);
            return agent.move(state, history);
        } finally {
            System.setOut(original);
        }
    }

    private static boolean terminal(Turn turn) {
        return turn == Turn.WHITEWIN || turn == Turn.BLACKWIN || turn == Turn.DRAW;
    }

    private static Turn opposite(Turn turn) { return turn == Turn.WHITE ? Turn.BLACK : Turn.WHITE; }

    private static Path reserveReport(Path directory) throws IOException {
        String timestamp = DateTimeFormatter.ofPattern("yyyyMMdd'T'HHmmssSSS'Z'")
                .withZone(ZoneOffset.UTC).format(Instant.now());
        for (int i = 0; ; i++) {
            Path path = directory.resolve(timestamp + "_" + String.format("%06d", i) + "_evaluation.jsonl");
            try { return Files.createFile(path); }
            catch (java.nio.file.FileAlreadyExistsException ignored) { }
        }
    }
}
