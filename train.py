"""Train TOKKI for one RBP, cell line and input condition."""
import argparse
from pathlib import Path

from tokki.data import CONDITIONS
from tokki.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="HDF5 file for one eCLIP assay.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this training run.")
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--batch-size", type=int, default=256, help="Number of 2,048-nt windows per update.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--cache-device", help="Where to cache each split (defaults to --device).")
    parser.add_argument("--seed", type=int, default=2048)
    args = parser.parse_args()
    metrics = train(
        args.data, args.output, args.condition,
        batch_size=args.batch_size, epochs=args.epochs, patience=args.patience,
        device=args.device, precision=args.precision, seed=args.seed, cache_device=args.cache_device,
    )
    print("Test metrics:", metrics)


if __name__ == "__main__":
    main()
