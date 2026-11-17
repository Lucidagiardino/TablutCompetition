package it.unibo.ai.didattica.competition.tablut.player;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.GameAshtonTablut;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

import java.io.OutputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.StringJoiner;
import java.util.logging.Handler;
import java.util.logging.Logger;

class RepetitionTest {
    public static void main(String[] args) throws Exception {
        testTurnAndCapture();
        testSearchBranch();
        // Four draws from evaluation_results/20261117T202411257Z_000000_evaluation.jsonl.
        replay(1, "d5-d8 i6-i7 e5-d5 a4-c4 g5-g4 a5-a4 d5-d7 a6-a7 f5-f7 i5-i6 g4-f4 "
                + "c4-c3 e3-h3 c3-c2 h3-g3 b5-b4 c5-c8 b4-b3 g3-h3 i6-i5 h3-g3 i5-i6");
        replay(3, "d5-d7 b5-b2 d7-c7 i6-i9 c7-d7 i9-i8 e4-h4 i5-i6 e5-d5 a5-b5 d5-d3 "
                + "b5-b3 e3-e4 e2-e3 d3-d5 e1-e2 c5-c8 a6-a5 c8-c5 a5-a6");
        replay(5, "c5-c8 f1-h1 f5-f2 i6-h6 e5-f5 h6-f6 f5-f3 i4-i3 g5-g2 i5-i4 f3-h3 "
                + "e1-f1 g2-g3 e2-e1 e4-f4 e1-e2 e3-d3 e2-e1 g3-g4 e1-e2 g4-h4 f9-f7 d3-a3 "
                + "e9-g9 f4-g4 e2-e1 g4-g3 e1-e2 a3-e3 e2-e1 e3-d3 e1-e2 f2-f3 e2-e1 d3-d2 "
                + "e1-e2 d5-d8 e2-e1 d2-d3 e1-e2 d3-d2");
        replay(9, "f5-f4 h5-h8 e7-g7 e2-b2 d5-d7 e1-e2 f4-g4 i5-h5 e3-h3 e2-e1 e5-f5 "
                + "e1-e2 f5-f4 e2-e1 c5-c8 e1-e2 f4-f5 e2-e1 f5-f3 e1-e3 f3-f4 b5-b4 c8-c5 "
                + "b4-b3 c5-c8 a5-b5 c8-c5 b5-b4 c5-c8 b4-c4 g7-e7 c4-c3 c8-c5 c3-c2 f4-e4 "
                + "f9-f4 h3-i3 e9-f9 g5-f5 a6-a5 g4-g3 a5-a6 i3-h3 f4-f3 e4-g4 i6-g6 "
                + "g4-e4 a6-a5 e4-g4 a5-a6");
        System.out.println("Repetition tests passed (all four draws matched the referee)");
        for (String report : args) replayReport(Path.of(report));
    }

    private static void replayReport(Path report) throws Exception {
        int draws = 0;
        JsonParser parser = new JsonParser();
        try (java.io.BufferedReader reader = Files.newBufferedReader(report)) {
            for (String line; (line = reader.readLine()) != null; ) {
                if (line.isBlank()) continue;
                JsonObject game = parser.parse(line).getAsJsonObject();
                if (!game.has("reason") || !"engine_draw".equals(game.get("reason").getAsString()))
                    continue;
                check(game.has("moves"), "Report lacks move history: " + report);
                StringJoiner moves = new StringJoiner(" ");
                for (JsonElement element : game.getAsJsonArray("moves")) {
                    JsonObject move = element.getAsJsonObject();
                    moves.add(move.get("from").getAsString() + "-" + move.get("to").getAsString());
                }
                check(game.getAsJsonArray("moves").size() == game.get("plies").getAsInt(),
                        "Report has an incomplete move history: " + report);
                replay(game.get("game").getAsInt(), moves.toString());
                draws++;
            }
        }
        System.out.println(report + ": " + draws + " draws replayed");
    }

    private static void testTurnAndCapture() {
        State white = SelfPlayRunner.createInitialState();
        RepetitionHistory first = RepetitionHistory.EMPTY.afterMove(white);
        check(!first.isDraw(), "The initial position is not already cached");
        State black = white.clone();
        black.setTurn(Turn.BLACK);
        RepetitionHistory second = first.afterMove(black);
        check(!second.isDraw(), "Same board with a different turn is not a repeat");
        check(second.afterMove(white).isDraw(), "Same board and turn must repeat");
        black.removePawn(0, 3);
        RepetitionHistory afterCapture = second.afterMove(black);
        check(!afterCapture.isDraw(), "Capture starts a new history");
        check(afterCapture.afterMove(black).isDraw(), "Post-capture position must be cached");
        // Restoring the piece is impossible in a game; use it to verify old keys are discarded.
        State restored = black.clone();
        restored.getBoard()[0][3] = Pawn.BLACK;
        check(!afterCapture.afterMove(restored).isDraw(), "Old states must not survive a capture");
    }

    private static void testSearchBranch() throws Exception {
        State state = SelfPlayRunner.createInitialState();
        Action action = new Action("d5", "d8", Turn.WHITE);
        State repeat = FastApply.apply(state, action);
        RepetitionHistory history = RepetitionHistory.EMPTY.afterMove(repeat).afterMove(state);
        MCTSNode root = new MCTSNode(state, null, null, 1.0);
        root.setRootHistory(history);
        check(!root.isRepetitionDraw(), "Root should not add itself again");
        check(new MCTSNode(repeat, action, root, 1.0).isRepetitionDraw(),
                "Search must see positions played before the root");

        State different = FastApply.apply(state, new Action("d5", "d7", Turn.WHITE));
        MCTSNode child = new MCTSNode(different, null, root, 1.0);
        check(!child.isRepetitionDraw(), "An unrelated branch must not be a draw");
        check(new MCTSNode(different.clone(), null, child, 1.0).isRepetitionDraw(),
                "Search must see repeated positions along the simulated branch");
        check(!new MCTSNode(different.clone(), null, root, 1.0).isRepetitionDraw(),
                "Sibling branches must not inherit each other's simulated moves");
    }

    private static void replay(int game, String line) throws Exception {
        State official = SelfPlayRunner.createInitialState();
        State simulated = official.clone();
        RepetitionHistory history = RepetitionHistory.EMPTY;
        Path logs = Files.createTempDirectory("tablut-repetition-test-");
        Logger logger = Logger.getLogger("GameLog");
        Handler[] before = logger.getHandlers();
        GameAshtonTablut referee = new GameAshtonTablut(official, 0, -1,
                logs.toString(), "white", "black");
        PrintStream original = System.out;
        String[] moves = line.split(" ");
        try (PrintStream quiet = new PrintStream(OutputStream.nullOutputStream())) {
            System.setOut(quiet);
            for (int i = 0; i < moves.length; i++) {
                String[] boxes = moves[i].split("-");
                Action move = new Action(boxes[0], boxes[1], official.getTurn());
                official = referee.checkMove(official, move);
                simulated = FastApply.apply(simulated, move);
                history = history.afterMove(simulated);
                if (history.isDraw()) simulated.setTurn(Turn.DRAW);
                String context = "Recorded game " + game + ", ply " + (i + 1) + " (" + moves[i] + ")";
                check((official.getTurn() == Turn.DRAW) == (i == moves.length - 1),
                        context + ": referee no longer matches the report");
                check(simulated.equals(official), context + ": simulator differs from referee");
            }
        } finally {
            System.setOut(original);
            for (Handler handler : logger.getHandlers()) {
                if (!Arrays.asList(before).contains(handler)) {
                    logger.removeHandler(handler);
                    handler.close();
                }
            }
        }
    }

    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
