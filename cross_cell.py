"""Test a frozen source-cell TOKKI checkpoint on the other cell line's held-out chromosomes."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys

import torch

from tokki.data import CONDITIONS, SHUFFLE_SEEDS, WindowDataset, assay_identity, chromosome_splits
from tokki.model import TOKKI
from tokki.training import evaluate


def source_settings(checkpoint_path, saved):
    """Read source assay and data split information without reopening the source HDF5."""
    if saved.get("selection_metric") != "pearson":
        raise ValueError("Cross-cell testing requires a checkpoint selected by validation PCC.")
    if "condition" in saved:
        return {
            "assay": saved["source"],
            "chromosomes": saved["chromosomes"],
            "condition": saved["condition"],
            "best_epoch": saved["epoch"],
            "batch_size": saved.get("batch_size", 256),
            "precision": saved["precision"],
        }

    # Manuscript checkpoints store some run metadata separately. Read the
    # companion record even when the checkpoint has moved to another machine.
    run_path = checkpoint_path.with_name("run.json")
    with run_path.open(encoding="utf-8") as handle:
        run = json.load(handle)
    signature = run["signature"]
    config = saved["config"]
    if config != signature["config"] or config["arch"] != "TileDirectIPProfile":
        raise ValueError("The checkpoint and run.json must describe the same TOKKI model.")
    training = signature["training"]
    if training["smoke"] or config["model"]["output_space"] != "linear log1p IP RPM":
        raise ValueError("Expected the manuscript TOKKI model with a linear IP readout.")
    seed = training["flank_shuffle_seed"]
    if seed is not None and seed != SHUFFLE_SEEDS["train"]:
        raise ValueError("The legacy shuffle seed differs from the manuscript protocol.")
    kind = "native" if seed is None else "shuffled"
    source_dir = Path(signature["data"]).parent
    return {
        "assay": {"cell": source_dir.name, "rbp": source_dir.parent.name,
                  "encode": source_dir.parent.parent.name},
        "chromosomes": training["chromosomes"],
        "condition": f"{config['input_length']}-{kind}",
        "best_epoch": saved["epoch"] + 1,
        "batch_size": training["batch_size"],
        "precision": run["args"]["precision"],
    }


def check_transfer(source, target, target_chromosomes):
    """Require one RBP, one ENCODE phase, two cells and held-out test chromosomes."""
    for field in ("rbp", "cell", "encode"):
        if not source["assay"].get(field) or not target.get(field):
            raise ValueError(f"Both assays need '{field}' metadata or an ENCODE phase/RBP/cell path.")
    for field in ("rbp", "encode"):
        if source["assay"][field] != target[field]:
            raise ValueError(f"Source and target {field} must match.")
    if source["assay"]["cell"] == target["cell"]:
        raise ValueError("Source and target must come from different cell lines.")
    chromosomes = source["chromosomes"]
    if not chromosomes["train"] or not chromosomes["validation"]:
        raise ValueError("Missing source training or validation chromosomes.")
    seen = set(chromosomes["train"]).union(chromosomes["validation"])
    overlap = seen.intersection(target_chromosomes)
    if overlap:
        raise ValueError(f"Target test overlaps source training or validation chromosomes: {sorted(overlap)}")


def test_transfer(checkpoint_path, target_path, device, precision=None, batch_size=None, cache_device="cpu"):
    """Score the target test split with the source checkpoint's input condition."""
    checkpoint_path = Path(checkpoint_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    source = source_settings(checkpoint_path, saved)
    condition = source["condition"]
    if condition not in CONDITIONS:
        raise ValueError(f"Unsupported TOKKI input condition: {condition}")
    validation_pcc = saved["validation"]["pearson"]
    if validation_pcc is None or not math.isfinite(validation_pcc):
        raise ValueError("The source checkpoint has no finite validation PCC.")

    target = assay_identity(target_path)
    test_chromosomes = chromosome_splits(target_path, splits=("test",))["test"]
    check_transfer(source, target, test_chromosomes)
    if batch_size is None:
        batch_size = source["batch_size"]
    if batch_size < 1:
        raise ValueError("The number of windows per batch must be positive.")
    if precision is None:
        precision = source["precision"]

    model = TOKKI()
    model.load_state_dict(saved["model"], strict=True)
    model.requires_grad_(False).to(device).eval()
    dataset = WindowDataset(target_path, "test", condition, cache_device)
    metrics = evaluate(model, dataset, batch_size, device, precision)
    return {
        "source": source["assay"], "target": target, "split": "test",
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "condition": condition, "precision": precision, "batch_size": batch_size,
        "best_epoch": source["best_epoch"], "source_validation_pcc": validation_pcc,
        "test_shuffle_seed": SHUFFLE_SEEDS["test"] if condition == "512-shuffled" else None,
        "source_train_chromosomes": source["chromosomes"]["train"],
        "source_validation_chromosomes": source["chromosomes"]["validation"],
        "target_test_chromosomes": test_chromosomes, "metrics": metrics,
        "undefined_metrics": [name for name, value in metrics.items() if value is None],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Source-cell best.pt.")
    parser.add_argument("--target", type=Path, required=True, help="Target-cell HDF5 file.")
    parser.add_argument("--output", type=Path, required=True, help="New result JSON file.")
    parser.add_argument("--device", default="cuda", help="Inference device, e.g. cuda:0 or cpu.")
    parser.add_argument("--precision", choices=("bf16", "fp32"), help="Defaults to the source precision.")
    parser.add_argument("--batch-size", type=int, help="2,048-nt windows per batch; defaults to the source setting.")
    parser.add_argument("--cache-device", default="cpu", help="Where to cache the target split.")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        result = test_transfer(args.checkpoint, args.target, args.device, args.precision,
                               args.batch_size, args.cache_device)
        text = json.dumps(result, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
        print(text)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError,
            subprocess.CalledProcessError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
