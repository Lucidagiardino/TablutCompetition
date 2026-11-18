#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/build.sh"
TEST_DIR="$SCRIPT_DIR/build/test-classes"
mkdir -p "$TEST_DIR"
javac -encoding UTF-8 -cp "$SCRIPT_DIR/tablut-player.jar" -d "$TEST_DIR" \
    "$SCRIPT_DIR/tests/it/unibo/ai/didattica/competition/tablut/player/SelfPlayTest.java" \
    "$SCRIPT_DIR/tests/it/unibo/ai/didattica/competition/tablut/player/EvaluationTest.java" \
    "$SCRIPT_DIR/tests/it/unibo/ai/didattica/competition/tablut/player/TacticsTest.java" \
    "$SCRIPT_DIR/tests/it/unibo/ai/didattica/competition/tablut/player/RepetitionTest.java"
java -cp "$TEST_DIR:$SCRIPT_DIR/tablut-player.jar" \
    it.unibo.ai.didattica.competition.tablut.player.SelfPlayTest
java -cp "$TEST_DIR:$SCRIPT_DIR/tablut-player.jar" \
    it.unibo.ai.didattica.competition.tablut.player.EvaluationTest
java -cp "$TEST_DIR:$SCRIPT_DIR/tablut-player.jar" \
    it.unibo.ai.didattica.competition.tablut.player.TacticsTest
java -cp "$TEST_DIR:$SCRIPT_DIR/tablut-player.jar" \
    it.unibo.ai.didattica.competition.tablut.player.RepetitionTest "$@"
