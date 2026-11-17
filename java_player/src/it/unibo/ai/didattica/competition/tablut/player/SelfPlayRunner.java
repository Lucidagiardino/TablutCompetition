package it.unibo.ai.didattica.competition.tablut.player;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonPrimitive;

import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;
import it.unibo.ai.didattica.competition.tablut.domain.StateTablut;
import it.unibo.ai.didattica.competition.tablut.domain.Action;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.FileAlreadyExistsException;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;

/**
 * Generates self-play training data for the neural network using bootstrap MCTS.
 *
 * Usage:
 *   java SelfPlayRunner <numGames> <outputPath> [simsPerMove] [seed]
 *
 * Each JSONL record:
 *   {"state": float[405], "policy": float[2592], "value": float}
 *
 * - state:  5-plane board encoding (see StateEncoder)
 * - policy: MCTS visit-count distribution over all 2592 action indices
 * - value:  game outcome from the side-to-move's perspective (+1 win, -1 loss, 0 draw)
 *
 * Pass the JSONL file to the teammate as the training dataset.
 */
public class SelfPlayRunner {

    private static final int MAX_MOVES_PER_GAME = 200;
    private static final int DEFAULT_SIMS       = 200;
    private static final int SAMPLE_MOVES       = 24; // plies, not full move pairs

    public static void main(String[] args) throws IOException {
        if (args.length < 2) {
            System.err.println(
                "Usage: SelfPlayRunner <numGames> <outputPath> [simsPerMove] [seed] [model.onnx]");
            System.exit(1);
        }
        int    numGames    = Integer.parseInt(args[0]);
        int    simsPerMove = args.length >= 3 ? Integer.parseInt(args[2]) : DEFAULT_SIMS;
        if (numGames < 1 || simsPerMove < 2)
            throw new IllegalArgumentException("Need at least 1 game and 2 simulations per move");
        long seed = args.length >= 4 ? Long.parseLong(args[3]) : new Random().nextLong();
        // Share one stream across games: resetting it per game would repeat openings.
        Random random = new Random(seed);

        NeuralNet neuralNet = args.length >= 5 ? new NeuralNet(args[4]) : null;
        MCTS mcts = neuralNet == null ? new MCTS() : new MCTS(neuralNet);
        Gson gson = new Gson();
        String outputPath = reserveOutputPath(args[1]).toString();

        System.out.printf("Generating %d games, %d MCTS sims/move → %s%n",
                numGames, simsPerMove, outputPath);
        System.out.printf("Self-play seed: %d; sampling first %d plies with root noise%n",
                seed, SAMPLE_MOVES);

        int totalRecords = 0;
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(outputPath))) {
            for (int game = 1; game <= numGames; game++) {
                int records = playGame(mcts, simsPerMove, gson, writer, random);
                totalRecords += records;
                if (game % 10 == 0 || game == numGames) {
                    System.out.printf("  Game %d/%d  total records: %d%n",
                            game, numGames, totalRecords);
                }
            }
        }
        System.out.println("Done. " + totalRecords + " training records written to " + outputPath);
        if (neuralNet != null) neuralNet.close();
    }

    /** Reserve a unique, chronologically sortable output name without overwriting runs. */
    private static Path reserveOutputPath(String requested) throws IOException {
        Path path = Paths.get(requested);
        Path directory = path.getParent() == null ? Paths.get("self_play_data") : path.getParent();
        Files.createDirectories(directory);
        String timestamp = DateTimeFormatter.ofPattern("yyyyMMdd'T'HHmmssSSS'Z'")
                .withZone(ZoneOffset.UTC).format(Instant.now());
        String filename = path.getFileName().toString();
        for (int suffix = 0; ; suffix++) {
            Path candidate = directory.resolve(timestamp + "_" + String.format("%06d", suffix)
                    + "_" + filename);
            try {
                return Files.createFile(candidate);
            } catch (FileAlreadyExistsException ignored) {
                // Another run used the same timestamp.
            }
        }
    }

    /**
     * Plays one full game and writes one JSONL record per turn.
     * Returns the number of records written.
     */
    private static int playGame(MCTS mcts, int simsPerMove,
                                Gson gson, BufferedWriter writer, Random random) throws IOException {
        State state = createInitialState();
        RepetitionHistory history = RepetitionHistory.EMPTY;

        // Accumulate (encodedState, policyTarget, turnAtStep) across the game
        List<float[]>  stateHistory  = new ArrayList<>();
        List<float[]>  policyHistory = new ArrayList<>();
        List<Turn>     turnHistory   = new ArrayList<>();

        for (int move = 0; move < MAX_MOVES_PER_GAME; move++) {
            Turn t = state.getTurn();
            if (t == Turn.WHITEWIN || t == Turn.BLACKWIN || t == Turn.DRAW) break;

            float[] encoded = StateEncoder.encode(state);

            MCTS.SearchResult result = mcts.searchForSelfPlay(state, simsPerMove, random, history);
            if (result.bestAction == null) break; // no legal moves

            stateHistory .add(encoded);
            policyHistory.add(result.policyTarget);
            turnHistory  .add(t);

            state = FastApply.apply(state, selectAction(state, result, move, random));
            history = history.afterMove(state);
            if (history.isDraw()) state.setTurn(Turn.DRAW);
        }

        // Determine winner after the game ends
        Turn finalTurn = state.getTurn();
        Turn winner; // WHITE, BLACK, or null for draw/max-moves
        if      (finalTurn == Turn.WHITEWIN) winner = Turn.WHITE;
        else if (finalTurn == Turn.BLACKWIN) winner = Turn.BLACK;
        else                                 winner = null; // draw or move-limit

        // Write one JSONL record per step with the now-known outcome
        for (int i = 0; i < stateHistory.size(); i++) {
            float value;
            if   (winner == null)              value =  0.0f;
            else if (turnHistory.get(i) == winner) value =  1.0f;
            else                               value = -1.0f;

            writer.write(buildRecord(gson, stateHistory.get(i), policyHistory.get(i), value));
            writer.newLine();
        }

        return stateHistory.size();
    }

    /**
     * Temperature 1 in the opening: sample proportional to visit counts.
     * Later use temperature 0 (most visited). The stored policy stays unchanged.
     */
    static Action selectAction(State state, MCTS.SearchResult result, int move,
                               Random random) throws IOException {
        if (move >= SAMPLE_MOVES || result.bestAction == null) return result.bestAction;
        double total = 0;
        for (float probability : result.policyTarget) total += probability;
        if (total <= 0) return result.bestAction;
        double threshold = random.nextDouble() * total;
        int lastVisited = -1;
        for (int i = 0; i < result.policyTarget.length; i++) {
            if (result.policyTarget[i] <= 0) continue;
            lastVisited = i;
            threshold -= result.policyTarget[i];
            if (threshold < 0) return StateEncoder.decodeAction(i, state);
        }
        // Floating-point rounding at the end must not select an unvisited move.
        return StateEncoder.decodeAction(lastVisited, state);
    }

    // ── JSONL serialisation ───────────────────────────────────────────────────

    private static String buildRecord(Gson gson, float[] state, float[] policy, float value) {
        JsonObject obj = new JsonObject();

        JsonArray stateArr = new JsonArray();
        for (float f : state) stateArr.add(new JsonPrimitive(f));
        obj.add("state", stateArr);

        JsonArray policyArr = new JsonArray();
        for (float f : policy) policyArr.add(new JsonPrimitive(f));
        obj.add("policy", policyArr);

        obj.addProperty("value", value);
        return gson.toJson(obj);
    }

    // ── Initial board setup ───────────────────────────────────────────────────

    /**
     * Returns a fresh StateTablut set up with the standard Ashton Tablut opening
     * position: 16 black pieces on the citadels, 8 white soldiers, king on (4,4).
     */
    static State createInitialState() {
        StateTablut state = new StateTablut();
        Pawn[][] board = new Pawn[9][9];

        // Fill empty
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++)
                board[r][c] = Pawn.EMPTY;

        // King on throne
        board[4][4] = Pawn.KING;

        // White soldiers
        int[][] whiteCells = {
            {2,4},{3,4},{4,2},{4,3},{4,5},{4,6},{5,4},{6,4}
        };
        for (int[] wc : whiteCells) board[wc[0]][wc[1]] = Pawn.WHITE;

        // Black soldiers on all citadel cells
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++)
                if (MoveGenerator.isCitadel(r, c)) board[r][c] = Pawn.BLACK;

        state.setBoard(board);
        state.setTurn(Turn.WHITE);
        return state;
    }
}
