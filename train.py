"""Train TablutNet, save resumable checkpoints, and export the best model."""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.onnx

from neural_network.model import TablutNet
from training.dataset import TablutDataset
from training.trainer import train


def reserve_output_path(requested: str) -> Path:
    """Reserve a unique timestamp-prefixed model path, preserving previous runs."""
    path = Path(requested)
    directory = Path("model_checkpoints") if path.parent == Path(".") else path.parent
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = 0
    while True:
        candidate = directory / f"{timestamp}_{suffix:06d}_{path.name}"
        try:
            candidate.touch(exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train TablutNet on self-play JSONL data and export to ONNX."
    )
    parser.add_argument("--data", required=True, help="Path to self-play JSONL")
    parser.add_argument("--output", required=True, help="Requested ONNX output filename")
    parser.add_argument("--device", default="cuda", help="cuda or cpu (default: cuda)")
    parser.add_argument("--epochs", type=int, default=50, help="Additional training epochs")
    parser.add_argument("--batch", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for a new run")
    parser.add_argument("--blocks", type=int, default=5, help="Residual blocks for a new run")
    parser.add_argument("--channels", type=int, default=64, help="CNN channels for a new run")
    parser.add_argument("--resume", default=None, help="Trusted .pt checkpoint to resume")
    return parser.parse_args()


def export_onnx(model: TablutNet, output_path: str, device: str) -> None:
    """Export state [batch, 405] to policy logits and value."""
    model.eval().cpu()
    dummy = torch.zeros(1, 405)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["state"],
        output_names=["policy_logits", "value"],
        dynamic_axes={
            "state": {0: "batch"},
            "policy_logits": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=18,
        do_constant_folding=True,
    )


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if not Path(args.data).exists():
        print(f"ERROR: data file not found: {args.data}", file=sys.stderr)
        sys.exit(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available — falling back to CPU")
        args.device = "cpu"

    print(f"Loading {args.data} ...")
    dataset = TablutDataset(args.data)
    print(f"  {len(dataset):,} training records loaded")

    checkpoint = None
    if args.resume is not None:
        # Checkpoints must come from a trusted source.
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        architecture = checkpoint["architecture"]
        args.blocks = architecture["blocks"]
        args.channels = architecture["channels"]
        print(
            f"Resuming from epoch {checkpoint['epoch']} "
            f"with {args.blocks} blocks and {args.channels} channels"
        )
        print("The checkpoint's optimizer settings, including learning rate, will be restored.")

    model = TablutNet(num_res_blocks=args.blocks, channels=args.channels)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])

    args.output = str(reserve_output_path(args.output))
    output_path = Path(args.output)
    latest_path = output_path.with_suffix(".latest.pt")
    best_path = output_path.with_suffix(".best.pt")

    print(f"\nTraining on {args.device} for {args.epochs} additional epochs, batch={args.batch} ...\n")
    train(
        model, dataset, epochs=args.epochs, batch_size=args.batch, lr=args.lr,
        device=args.device, latest_path=latest_path, best_path=best_path,
        blocks=args.blocks, channels=args.channels, checkpoint=checkpoint,
    )
    print(f"Latest checkpoint: {latest_path}")
    print(f"Best checkpoint:   {best_path}")

    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_checkpoint["model_state"])
    print(
        f"Exporting best checkpoint from epoch {best_checkpoint['epoch']} "
        f"(validation loss: {best_checkpoint['best_validation_loss']:.4f})"
    )
    print(f"\nExporting to {args.output} ...")
    export_onnx(model, args.output, args.device)
    print(f"Saved: {args.output}")

    try:
        import numpy as np
        import onnxruntime as ort

        session = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
        policy, value = session.run(None, {"state": np.zeros((1, 405), dtype=np.float32)})
        print(f"ONNX check OK — policy shape {policy.shape}, value shape {value.shape}")
    except ImportError:
        print("(onnxruntime not installed — skipping ONNX sanity check)")

    print("\nDone! Run the model-guided player with:")
    print('  java -cp "java_player/tablut-player.jar:onnxruntime.jar" \\')
    print("    it.unibo.ai.didattica.competition.tablut.player.TablutPlayer \\")
    print(f'    WHITE 60 localhost "{args.output}"')


if __name__ == "__main__":
    main()
