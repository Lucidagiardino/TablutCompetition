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
        EvaluationRunner.Agent illegal = state -> {
            try { return new Action("a1", "a2", state.getTurn()); }
            catch (Exception e) { throw new RuntimeException(e); }
        };
        JsonObject result = EvaluationRunner.playGame(config, illegal, illegal, Turn.WHITE, 42, 1);
        check("loss".equals(result.get("outcome").getAsString()), "Illegal move must lose");
        check("illegal_move_forfeit".equals(result.get("reason").getAsString()), "Forfeit reason");
        check("a1-a2".equals(result.get("illegal_move").getAsString()), "Record illegal move");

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
        System.out.println("Evaluation tests passed");
    }

    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
