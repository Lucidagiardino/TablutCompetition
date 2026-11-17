package it.unibo.ai.didattica.competition.tablut.player;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

public class EvaluationTest {
    public static void main(String[] args) throws Exception {
        Path dir = Files.createTempDirectory("tablut-evaluation-test-");
        EvaluationRunner.Config config = new EvaluationRunner.Config();
        config.candidate = "test-candidate";
        config.opponent = "test-opponent";
        config.outputDir = dir;
        config.openingPlies = 0;
        config.maxPlies = 4;
        EvaluationRunner.Agent illegal = (state, history) -> {
            try { return new Action("a1", "a2", state.getTurn()); }
            catch (Exception e) { throw new RuntimeException(e); }
        };
        JsonObject result = EvaluationRunner.playGame(config, illegal, illegal, Turn.WHITE, 42, 1);
        check("loss".equals(result.get("outcome").getAsString()), "Illegal move must lose");
        check("illegal_move_forfeit".equals(result.get("reason").getAsString()), "Forfeit reason");
        check("a1-a2".equals(result.get("illegal_move").getAsString()), "Record illegal move");
        check(result.getAsJsonArray("moves").size() == 0, "Illegal moves must not enter accepted history");

        EvaluationRunner.main(new String[]{"--candidate", "bootstrap", "--opponent", "bootstrap",
                "--games", "2", "--simulations", "2", "--seed", "42", "--opening-plies", "2",
                "--max-plies", "3", "--output-dir", dir.toString()});
        Path report;
        try (Stream<Path> paths = Files.list(dir)) {
            report = paths.filter(p -> p.toString().endsWith("_evaluation.jsonl")).findFirst().get();
        }
        List<String> lines = Files.readAllLines(report, StandardCharsets.UTF_8);
        check(lines.size() == 3, "Two games and a summary must be recorded");
        JsonParser parser = new JsonParser();
        JsonObject first = parser.parse(lines.get(0)).getAsJsonObject();
        JsonObject second = parser.parse(lines.get(1)).getAsJsonObject();
        check(!first.get("candidate_color").equals(second.get("candidate_color")), "Swap colors");
        check(first.get("seed").equals(second.get("seed")), "Paired games must share seed");
        check(first.get("opening").equals(second.get("opening")), "Paired openings must match");
        check("unfinished".equals(first.get("outcome").getAsString()), "Move limit is not an engine draw");
        check(first.get("budget_per_move").getAsInt() == 2, "Record search budget");
        for (JsonObject game : new JsonObject[]{first, second}) {
            check(game.getAsJsonArray("moves").size() == game.get("plies").getAsInt(),
                    "Every accepted ply must be recorded");
            for (int i = 0; i < game.getAsJsonArray("moves").size(); i++) {
                JsonObject move = game.getAsJsonArray("moves").get(i).getAsJsonObject();
                check(move.get("ply").getAsInt() == i + 1, "Plies must be ordered");
                check((i % 2 == 0 ? "W" : "B").equals(move.get("side").getAsString()),
                        "Record the moving side");
                check(move.get("opening").getAsBoolean() == (i < 2), "Mark opening moves");
                if (i < 2)
                    check(game.getAsJsonArray("opening").get(i).getAsString().equals(
                            move.get("from").getAsString() + "-" + move.get("to").getAsString()),
                            "Opening must match recorded moves");
            }
        }
        System.out.println("Evaluation tests passed");
    }

    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
