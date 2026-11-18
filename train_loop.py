"""Run model-guided Tablut training rounds until a candidate regresses."""

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from itertools import count
from pathlib import Path


PLAYER = "it.unibo.ai.didattica.competition.tablut.player"
CLASSPATH = "java_player/tablut-player.jar:onnxruntime.jar"


def settings():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incumbent", type=Path, help="Starting .onnx with a matching .best.pt")
    parser.add_argument("--first-round", type=int, default=1, help="Starting round label")
    parser.add_argument("--max-rounds", type=int, help="Optional cap for this invocation")
    parser.add_argument("--games", type=int, default=1000, help="Self-play games per round")
    parser.add_argument("--simulations", type=int, default=200, help="Self-play simulations per move")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--eval-simulations", type=int, default=200)
    parser.add_argument("--alphabeta-games", type=int, default=20)
    parser.add_argument("--alphabeta-time-ms", type=int, default=100)
    args = parser.parse_args()
    for name in ("first_round", "max_rounds", "games", "epochs", "batch", "alphabeta_time_ms"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if min(args.simulations, args.eval_simulations) < 2:
        parser.error("Simulation budgets must be at least two")
    if any(value < 2 or value % 2 for value in (args.eval_games, args.alphabeta_games)):
        parser.error("Evaluation game counts must be positive and even")
    return args


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Expected a nonempty file: {path}")
    return path


@dataclass(frozen=True)
class Match:
    wins: int
    losses: int
    draws: int
    unfinished: int

    @classmethod
    def read(cls, report, games):
        with report.open(encoding="utf-8") as stream:
            last = None
            for line in stream:
                if line.strip():
                    last = line
        summary = json.loads(last) if last is not None else {}
        keys = ("candidate_wins", "candidate_losses", "draws", "unfinished")
        totals = [summary.get(key) for key in keys]
        if (summary.get("type") != "summary"
                or any(type(n) is not int or n < 0 for n in totals)
                or sum(totals) != games):
            raise ValueError(f"Incomplete or invalid match summary: {report}")
        return cls(*totals)

    def decision(self):
        margin = self.wins - self.losses
        if margin > self.unfinished:
            return "win"
        if margin < -self.unfinished:
            return "loss"
        return "inconclusive" if self.unfinished else "tie"


def run_stage(command, log, output_pattern):
    """Stream a command to the terminal and log, then read its printed output path."""
    path = None
    with log.open("w", encoding="utf-8") as stream:
        stream.write(f"$ {shlex.join(command)}\n")
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                    stream.flush()
                    match = re.fullmatch(output_pattern, line.rstrip("\r\n"))
                    if match:
                        path = Path(match[1])
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise
    if path is None:
        raise ValueError(f"Command did not report its output path; see {log}")
    return require_file(path)


def model_files(model):
    return (model, model.with_suffix(".onnx.data"),
            model.with_suffix(".best.pt"), model.with_suffix(".latest.pt"))


def prune(owned_models, directory):
    """Keep the current champion and its predecessor; never scan for deletions."""
    while len(owned_models) > 2:
        model = owned_models[0]
        if model.parent.resolve() != directory.resolve() or model.suffix != ".onnx":
            raise ValueError(f"Refusing to prune a model outside this run: {model}")
        for path in model_files(model):
            path.unlink(missing_ok=True)
        owned_models.pop(0)
        print(f"Removed superseded model and checkpoints: {model}", flush=True)


def train_loop(args):
    incumbent = require_file(args.incumbent)
    if incumbent.suffix != ".onnx":
        raise ValueError("Incumbent must be an .onnx model")
    require_file(incumbent.with_suffix(".best.pt"))
    for path in map(Path, ("train.py", *CLASSPATH.split(":"))):
        require_file(path)

    Path("logs").mkdir(exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix="loop-", dir="logs"))
    models = Path("model_checkpoints") / logs.name
    models.mkdir(parents=True)
    reports = Path("evaluation_results") / logs.name
    owned_models = []
    marker = logs / "incumbent.txt"

    def record_incumbent():
        pending = marker.with_suffix(".tmp")
        pending.write_text(f"{incumbent}\n", encoding="utf-8")
        pending.replace(marker)

    def evaluate(candidate, opponent, log, games, budget, seed):
        report = run_stage(
            ["java", "-cp", CLASSPATH, f"{PLAYER}.EvaluationRunner",
             "--candidate", str(candidate), "--opponent", str(opponent),
             "--games", str(games), *budget, "--seed", str(seed),
             "--output-dir", str(reports)],
            log, r"Results: (.+)",
        )
        return Match.read(report, games)

    record_incumbent()
    print(f"Logs: {logs} | Incumbent file: {marker}", flush=True)
    for completed in count(1):
        round_number = args.first_round + completed - 1
        label = f"round{round_number}"
        print(f"Starting {label} from {incumbent}", flush=True)
        data = run_stage(
            ["java", "-cp", CLASSPATH, f"{PLAYER}.SelfPlayRunner",
             str(args.games), f"{logs.name}_{label}.jsonl", str(args.simulations),
             str(1000 + round_number), str(incumbent)],
            logs / f"{label}-self-play.log", r"Done\. \d+ training records written to (.+)",
        )
        candidate = run_stage(
            [sys.executable, "-u", "train.py", "--data", str(data),
             "--resume", str(incumbent.with_suffix(".best.pt")),
             "--output", str(models / f"{label}.onnx"), "--device", args.device,
             "--epochs", str(args.epochs), "--batch", str(args.batch)],
            logs / f"{label}-train.log", r"Saved: (.+)",
        )
        if candidate.parent.resolve() != models.resolve() or not candidate.name.endswith(f"_{label}.onnx"):
            raise ValueError(f"Unexpected model output: {candidate}")
        require_file(candidate.with_suffix(".best.pt"))

        result = evaluate(candidate, incumbent, logs / f"{label}-head-to-head.log",
                          args.eval_games, ("--simulations", str(args.eval_simulations)),
                          2000 + round_number)
        decision = result.decision()
        stop = decision in ("loss", "inconclusive")
        if decision == "win":
            incumbent = candidate
            owned_models.append(candidate)
            record_incumbent()
            prune(owned_models, models)
            print(f"Promoted: {incumbent}", flush=True)
        elif decision == "tie":
            print(f"Tied. Keeping {incumbent} for the next round.", flush=True)

        if completed % 3 == 0:
            print(f"Benchmarking {incumbent} against alpha-beta", flush=True)
            evaluate(incumbent, "alphabeta", logs / f"{label}-alphabeta.log",
                     args.alphabeta_games, ("--time-ms", str(args.alphabeta_time_ms)), 123)
        if stop:
            print(f"Stopping: {label} head-to-head result is {decision}.", flush=True)
        if stop or completed == args.max_rounds:
            break

    print(f"Best model: {incumbent}", flush=True)


if __name__ == "__main__":
    try:
        train_loop(settings())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Training loop stopped: {error}")
    except KeyboardInterrupt:
        sys.exit("\nInterrupted; the last promoted model is recorded in the run's incumbent.txt.")
