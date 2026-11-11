#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_SRC="$SCRIPT_DIR/../java_engine/TablutCompetition/Tablut/src"
LIB_DIR="$SCRIPT_DIR/../java_engine/TablutCompetition/Tablut/lib"
BUILD_DIR="$SCRIPT_DIR/build"
JAR_FILE="$SCRIPT_DIR/tablut-player.jar"

echo "=== Cleaning build directory ==="
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

echo "=== Compiling sources ==="
# Collect all .java files from both source trees
find "$SCRIPT_DIR/src" "$ENGINE_SRC" -name "*.java" > "$BUILD_DIR/sources.txt"

javac -encoding ISO-8859-1 \
      -cp "$LIB_DIR/gson-2.2.2.jar:$LIB_DIR/commons-cli-1.4.jar" \
      -d "$BUILD_DIR/classes" \
      --source-path "$SCRIPT_DIR/src:$ENGINE_SRC" \
      @"$BUILD_DIR/sources.txt"

echo "=== Extracting gson into build ==="
mkdir -p "$BUILD_DIR/classes"
cd "$BUILD_DIR/classes" && jar xf "$LIB_DIR/gson-2.2.2.jar" && cd "$SCRIPT_DIR"

echo "=== Packaging fat JAR ==="
jar cfe "$JAR_FILE" \
    it.unibo.ai.didattica.competition.tablut.player.TablutPlayer \
    -C "$BUILD_DIR/classes" .

echo "=== Done: $JAR_FILE ==="
