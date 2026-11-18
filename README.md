# TablutCompetition

An AlphaZero-style AI for the Ashton Tablut board game, built for a university competition where two agents play each other over a socket connection.

---

## How the codebase works

### The game

Tablut is a 9×9 asymmetric board game. White has a **king** (starts at center) and 8 soldiers; black has 16 soldiers arranged around 4 corner citadels. Win conditions are completely different for each side:

- **White wins** by moving the king to any border cell
- **Black wins** by surrounding the king on all 4 sides (or 3 sides + throne/citadel)

Pieces capture by custodian: move a piece so an opponent is sandwiched between it and another friendly piece.

### Two players, one brain

The NN doesn't have separate "white mode" and "black mode". It always answers one question: **"how likely am I to win from here, whoever I am right now?"** The board encoding includes a **turn flag plane** (all 1.0 = white's turn, all 0.0 = black's turn) so the network automatically learns the asymmetric win conditions from data, not from hardcoded rules.

### The pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  Java side (you)                   │  Python side (teammate)     │
│                                    │                             │
│  SelfPlayRunner                    │  train.py                   │
│    └─ MCTS search both sides       │    └─ TablutDataset         │
│    └─ FastApply (zero I/O moves)   │    └─ TablutNet (ResNet)    │
│    └─ write JSONL records          │    └─ trainer.py            │
│            │                       │            │                │
│            └──── self_play.jsonl ──┘            └── model.onnx  │
│                                                       │          │
│  AlphaZeroPlayer ◄────────────────────────────────────┘         │
│    └─ MCTS + NeuralNet.java (ONNX Runtime)                       │
└─────────────────────────────────────────────────────────────────┘
```

### Key files

| File | What it does |
|---|---|
| `java_player/src/.../player/TablutPlayer.java` | Current competition player — iterative-deepening alpha-beta search |
| `java_player/src/.../player/AlphaBeta.java` | Alpha-beta implementation with move ordering |
| `java_player/src/.../player/Heuristic.java` | Hand-tuned position evaluator (king distance, open routes, soldier counts) |
| `java_player/src/.../player/FastApply.java` | Zero-I/O state cloner — applies a move without file logging (critical for MCTS speed) |
| `java_player/src/.../player/MoveGenerator.java` | Generates all legal moves for a given state |
| `java_player/src/.../player/StateEncoder.java` | Converts board state → `float[405]` tensor; converts move → action index [0, 2591] |
| `java_player/src/.../player/MCTS.java` | Monte Carlo Tree Search — works in bootstrap mode (no NN) and NN-guided mode |
| `java_player/src/.../player/MCTSNode.java` | MCTS tree node (visit count, total value, prior probability, children) |
| `java_player/src/.../player/SelfPlayRunner.java` | Generates training data: plays N games, writes one JSONL record per board position |
| `java_player/src/.../player/NeuralNet.java` | Optional ONNX Runtime wrapper — loads `model.onnx`, runs inference from Java |
| `neural_network/model.py` | PyTorch ResNet: policy head (2592 move logits) + value head (position score) |
| `training/trainer.py` | Training loop: soft cross-entropy policy loss + MSE value loss, Adam, cosine LR |
| `train.py` | CLI entry point — load data, train, export ONNX, sanity check |

### How MCTS search works

Each move in the actual game, MCTS runs hundreds of simulations within the time budget:

1. **Select** — walk down the tree picking the child with the best UCB score (balances exploitation vs. exploration)
2. **Expand** — at an unvisited node, ask the NN for a value estimate and policy priors for all legal moves
3. **Backup** — propagate the value back up the tree, flipping sign at each level (opponent's perspective)
4. **Repeat** until time runs out, then play the most-visited move

There is no fixed depth limit. MCTS naturally goes deeper on promising lines (high visit counts → UCB keeps selecting them → tree deepens) and shallower on bad ones. With 200 sims, the best lines reach ~6–10 moves deep; with 800 sims, deeper still.

### Board encoding (5 planes × 9×9 = 405 floats)

| Plane | Contents |
|---|---|
| 0 | White soldiers (1.0 = occupied) |
| 1 | Black soldiers |
| 2 | King position |
| 3 | Turn flag — broadcast 1.0 (white's turn) or 0.0 (black's turn) across all 81 cells |
| 4 | Static citadel positions (never changes) |

### Action encoding (2592 slots)

Every possible move: `from_cell × 32 + direction × 8 + (distance − 1)`
where direction ∈ {0=up, 1=down, 2=left, 3=right} and distance ∈ [1..8].
Most slots are illegal for any given position; MCTS only uses legal ones.

---

## Training Guide

**You do not need to write any code.** Everything is already implemented — follow the steps below.

### Output locations

Self-play saves bare output filenames under `self_play_data/`, and training
saves bare model filenames under `model_checkpoints/`. Both add a UTC timestamp
prefix (for example, `20261117T120000123Z_000000_self_play_data.jsonl`) so sorting by
name puts runs in chronological order and previous files are not overwritten.
If an output argument includes a directory, that directory is used instead.
Each command prints its actual output path. Use that printed path as the input
to the next command; filenames shown below are illustrative.

---

## Prerequisites

| Tool | Version | Why |
|---|---|---|
| Java JDK | 11+ | Builds and runs the game engine |
| Python | 3.12+ | Runs training |
| NVIDIA GPU | — | Strongly recommended for training (CUDA) |

---

## Step 1 — Build the Java player

```bash
cd java_player/
bash build.sh
```

This produces `java_player/tablut-player.jar`. Only needed once (or after any Java code change).

---

## Step 2 — Generate training data

Run the self-play engine to produce a JSONL file. The third argument is the number of MCTS simulations per move — more sims = richer policy signal but slower generation.

```bash
# Fast bootstrap (good starting point, ~0.5 s/move)
java -cp java_player/tablut-player.jar \
  it.unibo.ai.didattica.competition.tablut.player.SelfPlayRunner \
  100 self_play_data.jsonl 200

# Better quality (richer policy distribution, ~2 s/move)
java -cp java_player/tablut-player.jar \
  it.unibo.ai.didattica.competition.tablut.player.SelfPlayRunner \
  100 self_play_data.jsonl 800

# Quick test (noisy policy, fastest — use to verify pipeline works end-to-end)
java -cp java_player/tablut-player.jar \
  it.unibo.ai.didattica.competition.tablut.player.SelfPlayRunner \
  10 self_play_data.jsonl 50
```

**What it generates:** `self_play_data.jsonl` — one JSON line per board position from each game.

Self-play mixes Dirichlet exploration noise into root priors (alpha 0.3,
25% noise) on every turn. For the first 24 plies it samples moves proportional
to MCTS visit counts; afterward it plays the most-visited move. Training policies
are normalized visit counts over the moves kept by the root tactical
check (a one-hot target if an immediate win is found). Normal `MCTS.search`
does not add noise.

An optional fourth argument sets the random seed for reproducible runs:

```bash
java -cp java_player/tablut-player.jar \
  it.unibo.ai.didattica.competition.tablut.player.SelfPlayRunner \
  100 data_seed42.jsonl 200 42
```

Without a seed, a new seed is generated and printed. One random stream is shared
across all games, so games within a run do not reset to the same opening.
Some shared opening positions are normal; entire games should no longer repeat
systematically. Use different seeds for separate data-generation runs.
Each run creates a new timestamped output file. At least two simulations per
move are required to produce a visit-count target.

For model-guided self-play, install the Java ONNX Runtime JAR and pass the
model as the fifth argument (the seed is required when specifying a model):

```bash
curl -L -o onnxruntime.jar https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.20.0/onnxruntime-1.20.0.jar
java -cp "java_player/tablut-player.jar:onnxruntime.jar" \
  it.unibo.ai.didattica.competition.tablut.player.SelfPlayRunner \
  100 data_v2.jsonl 200 42 model_checkpoints/REPLACE_WITH_PRINTED_MODEL_PATH.onnx
```

Keep any ONNX external-data file (such as `model.onnx.data`) next to its model.
The bootstrap mode does not require the ONNX Runtime JAR.

Run the self-play regression tests with `bash java_player/test-self-play.sh`.

Each line looks like:
```json
{
  "state":  [0.0, 0.0, ..., 1.0],   // float[405] — 5-plane board encoding
  "policy": [0.0, ..., 0.42, 0.18], // float[2592] — MCTS visit-count distribution
  "value":  1.0                      // +1 = side-to-move won, -1 = lost, 0 = draw
}
```

Typical output: `100 games × ~50 moves = ~5,000 records ≈ 5 MB`.

---

## Step 3 — Set up Python

```bash
# Install GPU PyTorch for NVIDIA 4060 (CUDA 12.x)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install all other dependencies
pip install -e .
```

---

## Step 4 — Train the model

```bash
python train.py \
  --data    self_play_data/REPLACE_WITH_PRINTED_DATA_PATH.jsonl \
  --output  model.onnx \
  --device  cuda \
  --epochs  50 \
  --batch   256
```

This trains the network, exports `model.onnx`, and runs a quick sanity check on the ONNX file. The script prints per-epoch loss and ends with the exact Java command to use the model.

### Training options

| Flag | Default | Description |
|---|---|---|
| `--data` | required | Path to the JSONL file from Step 2 |
| `--output` | required | Where to write `model.onnx` |
| `--device` | `cpu` | `cuda` for GPU, `cpu` as fallback |
| `--epochs` | `50` | Training passes over the full dataset |
| `--batch` | `256` | Batch size (256 is fine for 4060's 8 GB VRAM) |
| `--lr` | `1e-3` | Learning rate (Adam) |
| `--blocks` | `5` | Residual blocks in the network (more = larger model) |
| `--channels` | `128` | CNN channel width (more = larger model) |

---

## What you get

`model.onnx` — the trained model, ready to load in the Java player.

Pass it to the competition player at game time (with the ONNX Runtime JAR
from the self-play instructions on the classpath):
```bash
java -cp "java_player/tablut-player.jar:onnxruntime.jar" \
  it.unibo.ai.didattica.competition.tablut.player.TablutPlayer \
  WHITE 60 localhost model_checkpoints/REPLACE_WITH_PRINTED_MODEL_PATH.onnx
```

---

## Scaling up for overnight / multi-day training

The model gets significantly stronger with more data and more sims. Recommended progression:

### Quick first run (~30 min on 4060)
```bash
# Generate
java -cp java_player/tablut-player.jar \
  it.unibo.ai.didattica.competition.tablut.player.SelfPlayRunner \
  100 data_v1.jsonl 200
# Train
python train.py --data data_v1.jsonl --output model_v1.onnx --device cuda \
  --epochs 50 --batch 256 --blocks 5 --channels 128
```

### Overnight run (~8–12 hours on 4060)
```bash
# Generate — 1,000 games, 800 sims/move gives much richer policy distributions
java -cp java_player/tablut-player.jar \
  it.unibo.ai.didattica.competition.tablut.player.SelfPlayRunner \
  1000 data_v2.jsonl 800
# Train — larger model, more epochs
python train.py --data data_v2.jsonl --output model_v2.onnx --device cuda \
  --epochs 150 --batch 512 --blocks 10 --channels 256
```

### Multi-day iterative training

Once you have `model_v1.onnx`, use it in the Java MCTS for round 2 self-play. The NN now guides exploration (better policy priors + better value estimates) → higher quality games → better training data for round 3.

```
Round 1: heuristic MCTS × 100 games  → data_v1.jsonl → model_v1.onnx  (bootstrap)
Round 2: NN MCTS v1   × 500 games    → data_v2.jsonl → model_v2.onnx  (much better)
Round 3: NN MCTS v2   × 1000 games   → data_v3.jsonl → model_v3.onnx  (strong)
```

Each round can use the previous model through the fifth self-play argument.
Improvement is not guaranteed; evaluate each model against previous versions.

#### Automated training loop

From the repo root, with the player JAR built and `onnxruntime.jar` available:

```bash
.venv/bin/python -u train_loop.py model_checkpoints/INCUMBENT.onnx \
  --first-round 6 --max-rounds 3
```

The starting `.onnx` needs its matching `.best.pt` and any `.onnx.data` sidecar.
Each round generates 1,000 fresh games at 200 simulations per move, trains for
10 additional epochs, and plays 100 color-balanced games against the current
best model at 200 simulations per move. A head-to-head win promotes the new
model; a loss stops the loop. A tie keeps the current model for the next round.
If unfinished games could change the verdict, the loop stops without promotion.
Every third completed round also benchmarks the current best model against
alpha-beta (20 games, 100 ms per move, seed 123).
The benchmark is informational. Omit `--max-rounds` to run until a stop condition.

The loop keeps the starting model and the two most recent models it promoted.
It deletes only older promoted models and their checkpoint files created by
this invocation. Rejected models, existing files, datasets, logs, and reports
are not deleted. Check `logs/loop-*/incumbent.txt` for the latest promoted model
in each run, including after interruption.

| Setting | 100 games, 200 sims | 1000 games, 800 sims |
|---|---|---|
| Data size | ~5 MB, ~5K records | ~200 MB, ~50K records |
| Generation time | ~2 min | ~8 hours |
| Training time (4060) | ~5 min | ~1–2 hours |
| Model quality | Weak first model | Significantly stronger |

---

## Testing against the competition engine right now

The alpha-beta player (`TablutPlayer`) is fully functional and can play against the competition server today — no model needed.

### Head-to-head evaluation

`EvaluationRunner` uses a separate `GameAshtonTablut` referee for each game.
It alternates the candidate's color and uses the same seeded random opening in
each pair of games. Use an even game count for balanced colors. For example:

```bash
bash java_player/build.sh
java -cp "java_player/tablut-player.jar:onnxruntime.jar" \
  it.unibo.ai.didattica.competition.tablut.player.EvaluationRunner \
  --candidate model_checkpoints/CANDIDATE.onnx \
  --opponent model_checkpoints/PREVIOUS.onnx \
  --games 100 --simulations 200 --seed 42
```

Replace the paths with actual model filenames. The opponent can also be
`bootstrap` (heuristic MCTS) or `alphabeta`. For alpha-beta comparisons,
specify a shared per-move time budget instead of a simulation budget:

```bash
java -cp "java_player/tablut-player.jar:onnxruntime.jar" \
  it.unibo.ai.didattica.competition.tablut.player.EvaluationRunner \
  --candidate model_checkpoints/CANDIDATE.onnx \
  --opponent alphabeta --games 100 --time-ms 1000 --seed 42
```

Search budgets are approximate, not hard timeouts: a search iteration may
finish after the time limit. MCTS search uses deterministic selection without
self-play noise; the seed randomizes the shared opening, not the search.
Defaults are 2 games, 200 simulations, seed 42, 4 opening plies, and a
300-ply limit. Configure the latter with `--opening-plies` and `--max-plies`.
The referee uses the server defaults of zero repeated moves allowed and an
unlimited repetition cache. A move-limit game is recorded as `unfinished`,
not a draw. Illegal moves and missing moves are recorded as forfeits; the
runner does not silently substitute another move.

Results are written as timestamped JSONL files in `evaluation_results/` (or
the directory supplied with `--output-dir`). Each game record includes
players, color, seeds, opening, budget, result and reason, followed by a
summary record. Each game's `moves` array records accepted moves in order,
including ply, side, origin, destination and whether it was an opening move.
Illegal attempted moves are recorded separately as forfeits, not as accepted
moves. Older reports do not contain move histories. Engine log files are stored
under that directory. Keep budgets,
opening settings and baselines fixed between runs, and use many games before
drawing conclusions about strength.

MCTS (both bootstrap and model-guided) now accounts for repetition in the played
game and its simulated lines. Like the default Ashton referee, it scores the
first recurrence of the same board and side to move as a draw and clears the
history on capture. Self-play uses the same rule when recording game outcomes.
This does not change the alpha-beta baseline. Compare models under the same
search version, and use fresh data if you want repetition-aware training targets.

Before searching, both MCTS modes take a win in one move if available. Otherwise
they exclude moves that let the opponent win immediately, provided at least one
move avoids that reply. Repetition draws remain available, and if every move
allows an immediate loss the search keeps all legal moves. This also applies
to self-play, so it affects future training targets.

**Terminal 1 — start the server:**
```bash
java -jar java_engine/TablutCompetition/Tablut/Executables/Server.jar
```

**Terminal 2 — run your player as White:**
```bash
bash runmyplayer.sh WHITE 60 localhost
```

**Terminal 3 — run an opponent as Black (Random player for testing):**
```bash
java -jar java_engine/TablutCompetition/Tablut/Executables/RandomPlayer.jar BLACK 60 localhost
```

A game window should appear. Your player searches with iterative-deepening alpha-beta; the random player makes random legal moves.

To play your player against itself:
```bash
bash runmyplayer.sh WHITE 60 localhost   # Terminal 2
bash runmyplayer.sh BLACK 60 localhost   # Terminal 3
```

---

## Neural network architecture

```
Input: float[405]  →  reshape [5, 9, 9]  (5 board planes)
  │
  ├─ Stem: Conv(5→128, 3×3) → BN → ReLU
  │
  ├─ N × ResBlock(128): Conv → BN → ReLU → Conv → BN → skip + ReLU
  │
  ├─ Policy head: Conv(128→32, 1×1) → reorder → flatten → 2592 logits
  │
  └─ Value head:  Conv(128→1, 1×1) → BN → flatten → Linear(81→64) → Linear(64→1) → tanh
```

**Loss:** `softmax_cross_entropy(policy_logits, mcts_visit_distribution)` + `mse(value_pred, game_outcome)`

Default: 5 residual blocks × 128 channels = ~3M parameters. Overnight: 10 blocks × 256 channels = ~25M parameters.
