import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_loop


class TrainLoopTest(unittest.TestCase):
    def test_promotion_cleanup_benchmark_tie_and_stop(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            head_to_head, benchmarks = self.run_loop(
                [(6, 4, 0, 0)] * 3 + [(4, 4, 2, 0), (4, 6, 0, 0)]
            )
            initial = Path("model_checkpoints/seed.onnx")
            r6, r7, r8, r9, r10 = [candidate for candidate, _ in head_to_head]
            self.assertEqual([opponent for _, opponent in head_to_head],
                             [initial, r6, r7, r8, r8])
            self.assertEqual(benchmarks, [(r8, "123", "100")])
            self.assertFalse(any(path.exists() for path in train_loop.model_files(r6)))
            for model in (initial, r7, r8, r9, r10):
                self.assertTrue(all(path.is_file() for path in train_loop.model_files(model)))
            self.assertEqual(Path("model_checkpoints/unrelated.onnx").read_text(), "keep")
            self.assertEqual(len(list(Path("self_play_data").glob("*.jsonl"))), 5)
            self.assertEqual(len(list(Path("evaluation_results").glob("*/*.jsonl"))), 6)
            marker = next(Path("logs").glob("loop-*/incumbent.txt"))
            self.assertEqual(marker.read_text().strip(), str(r8))

    def test_third_round_loss_benchmarks_incumbent_before_stopping(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            matches, benchmarks = self.run_loop([(6, 4, 0, 0)] * 2 + [(0, 10, 0, 0)])
            self.assertEqual(len(matches), 3)
            self.assertEqual(benchmarks, [(matches[1][0], "123", "100")])

    def test_unfinished_games_are_not_draws(self):
        self.assertEqual(train_loop.Match(3, 5, 0, 2).decision(), "inconclusive")
        self.assertEqual(train_loop.Match(3, 6, 0, 1).decision(), "loss")
        self.assertEqual(train_loop.Match(6, 3, 0, 1).decision(), "win")
        self.assertEqual(train_loop.Match(4, 4, 2, 0).decision(), "tie")

    def test_stage_logs_and_checks_exit_code(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            output = Path("file with spaces")
            output.write_text("data")
            log = Path("stage.log")
            command = [sys.executable, "-c", "print('Saved: file with spaces')"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(train_loop.run_stage(command, log, r"Saved: (.+)"), output)
                with self.assertRaises(subprocess.CalledProcessError):
                    train_loop.run_stage(
                        [sys.executable, "-c", command[-1] + "; raise SystemExit(2)"],
                        log, r"Saved: (.+)",
                    )
            self.assertIn("Saved: file with spaces\n", log.read_text())

    @staticmethod
    def run_loop(results):
        initial = Path("model_checkpoints/seed.onnx")
        initial.parent.mkdir()
        for file in train_loop.model_files(initial):
            file.write_text("seed")
        Path("model_checkpoints/unrelated.onnx").write_text("keep")
        for file in map(Path, ("train.py", *train_loop.CLASSPATH.split(":"))):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("placeholder")

        matches, benchmarks = [], []
        result_iter = iter(results)

        def stage(command, log, output_pattern):
            def arg(name):
                return command[command.index(name) + 1]

            if command[3].endswith(".SelfPlayRunner"):
                path = Path("self_play_data") / command[5]
                path.parent.mkdir(exist_ok=True)
                path.write_text("fake data")
                return path
            if "train.py" in command:
                path = Path(arg("--output"))
                path = path.with_name(f"timestamp_000000_{path.name}")
                for file in train_loop.model_files(path):
                    file.write_text("candidate")
                return path
            candidate, opponent = Path(arg("--candidate")), arg("--opponent")
            if opponent == "alphabeta":
                benchmarks.append((candidate, arg("--seed"), arg("--time-ms")))
                wins, losses, draws, unfinished = (0, 20, 0, 0)
            else:
                matches.append((candidate, Path(opponent)))
                wins, losses, draws, unfinished = next(result_iter)
            path = Path(arg("--output-dir")) / f"{log.stem}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(type="summary", candidate_wins=wins,
                                            candidate_losses=losses, draws=draws,
                                            unfinished=unfinished)) + "\n")
            return path

        argv = ["train_loop.py", str(initial), "--first-round", "6", "--eval-games", "10"]
        with patch.object(sys, "argv", argv), patch.object(train_loop, "run_stage", stage):
            with contextlib.redirect_stdout(io.StringIO()):
                train_loop.train_loop(train_loop.settings())
        return matches, benchmarks
