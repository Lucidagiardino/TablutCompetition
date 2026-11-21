# DeepBoard — Tablut competition player

DeepBoard plays Ashton Tablut using Monte Carlo tree search guided by the
bundled Round 21 ONNX model. It runs in Java without Python, a GPU, or training
data.

## Setup on Linux

Install JDK 17 and `curl`. From the repository root, run:

```bash
git submodule update --init --recursive
bash java_player/build.sh
curl --fail --location --output onnxruntime.jar \
  https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.20.0/onnxruntime-1.20.0.jar
```

For a VM that can run offline, leave `onnxruntime.jar` and the built
`java_player/tablut-player.jar` in place before exporting the image.

## Run the player

```bash
./runmyplayer.sh WHITE 60 localhost
```

The arguments are the assigned side (`WHITE` or `BLACK`), the server's per-move
timeout in seconds, and the competition server's hostname or IP address. Use
`localhost` only if the server is running on the same machine.

No optional arguments are needed for the submitted player. An optional fourth
argument, the path to a different `.onnx` file, overrides the bundled model.
Keep any ONNX external-data file next to its model without renaming it.

## Test locally

Start the Ashton server in one terminal:

```bash
java -jar java_engine/TablutCompetition/Tablut/Executables/Server.jar -t 60
```

Start DeepBoard in a second terminal with the command above. Then run the
random opponent in a third terminal:

```bash
java -jar java_engine/TablutCompetition/Tablut/Executables/RandomPlayer.jar BLACK 60 localhost
```
