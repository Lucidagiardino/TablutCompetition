#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 <WHITE|BLACK> <timeout_seconds> <server_address> [model.onnx]" >&2
    exit 1
fi

PLAYER_JAR="$SCRIPT_DIR/java_player/tablut-player.jar"
RUNTIME_JAR="$SCRIPT_DIR/onnxruntime.jar"
MODEL="${4:-$SCRIPT_DIR/models/20261120T120214465151Z_000000_round21.onnx}"

if [[ ! -r "$PLAYER_JAR" ]]; then
    echo "Player JAR not found. Run: bash \"$SCRIPT_DIR/java_player/build.sh\"" >&2
    exit 1
fi
if [[ ! -r "$RUNTIME_JAR" ]]; then
    echo "ONNX Runtime JAR not found at $RUNTIME_JAR. See README.md for setup." >&2
    exit 1
fi
if [[ ! -r "$MODEL" ]]; then
    echo "ONNX model not found: $MODEL" >&2
    exit 1
fi

exec java -cp "$PLAYER_JAR:$RUNTIME_JAR" \
    it.unibo.ai.didattica.competition.tablut.player.TablutPlayer \
    "$1" "$2" "$3" "$MODEL"
