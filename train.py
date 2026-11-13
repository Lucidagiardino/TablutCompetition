"""
Main file of the project, this is where the training components are coordinated.

Usage (from the repo root):
    python train.py --data self_play_data.jsonl --output model.onnx --device cuda

After training, hand model.onnx to the Java player:
    java AlphaZeroPlayer WHITE 60 localhost model.onnx
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.onnx

from neural_network.model import TablutNet
from training.trainer import train
from training.dataset import TablutDataset


def parse_args():
    p = argparse.ArgumentParser(
        description="Train TablutNet on self-play JSONL data and export to ONNX."
    )
    p.add_argument("--data",     required=True,       help="Path to self_play_data.jsonl")
    p.add_argument("--output",   required=True,       help="Where to write model.onnx")
    p.add_argument("--device",   default="cuda",       help="cuda or cpu  (default: cuda)")
    p.add_argument("--epochs",   type=int,   default=50,   help="Training epochs  (default: 50)")
    p.add_argument("--batch",    type=int,   default=256,  help="Batch size       (default: 256)")
    p.add_argument("--lr",       type=float, default=1e-3, help="Learning rate    (default: 1e-3)")
    p.add_argument("--blocks",   type=int,   default=5,    help="Residual blocks  (default: 5)")
    p.add_argument("--channels", type=int,   default=64,  help="CNN channels     (default: 64)")
    return p.parse_args()


def export_onnx(model: TablutNet, output_path: str, device: str) -> None:
    """
    Export the trained model to ONNX.
    Java NeuralNet.java expects:
      input  "state"         shape [1, 405]
      output "policy_logits" shape [1, 2592]
      output "value"         shape [1, 1]
    """
    model.eval().cpu()
    dummy = torch.zeros(1, 405)#We use a training sample to give the model the information about the shape and data type

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["state"],#Inputs of the model
        output_names=["policy_logits", "value"],#Outputs of the model
        dynamic_axes={#This lets us use different dimensions for the batches
            "state":         {0: "batch"},
            "policy_logits": {0: "batch"},
            "value":         {0: "batch"},
        },
        opset_version=18,
        do_constant_folding=True,
    )


def main() -> None:
    args = parse_args()

    # ── Validate inputs ───────────────────────────────────────────────────
    if not Path(args.data).exists():
        print(f"ERROR: data file not found: {args.data}", file=sys.stderr)
        sys.exit(1)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available — falling back to CPU")
        args.device = "cpu"

    # ── Load data ─────────────────────────────────────────────────────────
    print(f"Loading {args.data} ...")
    dataset = TablutDataset(args.data)
    print(f"  {len(dataset):,} training records loaded")

    # ── Build model ───────────────────────────────────────────────────────
    model = TablutNet(num_res_blocks=args.blocks, channels=args.channels)
    n_params = sum(p.numel() for p in model.parameters())

    # ── Train ─────────────────────────────────────────────────────────────
    print(f"\nTraining on {args.device} for {args.epochs} epochs, batch={args.batch}, lr={args.lr} ...\n")
    train(model, dataset, epochs=args.epochs, batch_size=args.batch,
          lr=args.lr, device=args.device)

    # ── Export ONNX ───────────────────────────────────────────────────────
    print(f"\nExporting to {args.output} ...")
    export_onnx(model, args.output, args.device)
    print(f"Saved: {args.output}")

    # ── Quick sanity check ────────────────────────────────────────────────
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
        dummy_np = np.zeros((1, 405), dtype=np.float32)
        policy_out, value_out = sess.run(None, {"state": dummy_np})
        print(f"ONNX check OK — policy shape {policy_out.shape}, value shape {value_out.shape}")
    except ImportError:
        print("(onnxruntime not installed — skipping ONNX sanity check)")

    print(f"\nDone! Hand model.onnx to the Java player:")
    print(f"  java AlphaZeroPlayer WHITE 60 localhost {args.output}")


if __name__ == "__main__":
    main()
