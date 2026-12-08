"""Train an assay-specific TOKKI model and evaluate its best validation checkpoint."""
import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import WINDOW_LENGTH, WindowDataset, assay_identity, chromosome_splits
from .metrics import profile_metrics
from .model import TOKKI


def autocast_context(device, precision):
    """Keep weights and loss in FP32. Use BF16 only in the model's forward pass."""
    device = torch.device(device)
    if precision == "fp32":
        return nullcontext()
    if precision != "bf16" or device.type != "cuda":
        raise ValueError("Use 'bf16' on a supported CUDA GPU, or 'fp32' on CPU/GPU.")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise ValueError(f"Device {device} does not support BF16 training.")
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def learning_rate(step, steps_per_epoch, epochs):
    """Return the learning rate for one optimizer update (step starts at zero)."""
    warmup = 3 * steps_per_epoch
    if step < warmup:
        fraction = step / max(warmup - 1, 1)
        return 1e-4 + (3e-4 - 1e-4) * fraction
    updates = epochs * steps_per_epoch
    fraction = (step - warmup + 1) / (updates - warmup)
    return 1e-6 + (3e-4 - 1e-6) * (1.0 + math.cos(math.pi * fraction)) / 2.0


@torch.inference_mode()
def evaluate(model, dataset, batch_size, device, precision):
    """Stitch eight tiles before calculating PCC, CCC, Spearman and MSE on log-IP."""
    model.eval()
    prediction = np.empty((len(dataset), WINDOW_LENGTH), dtype=np.float32)
    target = np.empty_like(prediction)
    first = 0
    total_loss = 0.0
    for tiles, observed in dataset.batches(batch_size):
        tiles = tiles.to(device)
        observed = observed.to(device)
        with autocast_context(device, precision):
            fitted = model(tiles)
        profiles = fitted.float().reshape_as(observed)
        loss = F.smooth_l1_loss(profiles, observed)
        stop = first + len(observed)
        prediction[first:stop] = profiles.cpu().numpy()
        target[first:stop] = observed.cpu().numpy()
        total_loss += loss.item() * len(observed)
        first = stop
    metrics = profile_metrics(prediction, target)
    metrics["loss"] = total_loss / len(dataset)
    return metrics


def _write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def train(data, output, condition, batch_size=256, epochs=50, patience=8, device="cuda",
          precision="bf16", seed=2048, cache_device=None):
    """Fit one input condition and test the checkpoint with highest validation PCC."""
    if min(epochs, batch_size, patience) < 1:
        raise ValueError("Epochs, batch size and patience must be positive.")
    device = torch.device(device)
    if cache_device is None:
        cache_device = device
    autocast_context(device, precision)
    splits = chromosome_splits(data)
    identity = assay_identity(data)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Training requires a new or empty output directory: {output}")
    # Exclusive creation keeps two jobs from mixing results in the same directory.
    with (output / "run.json").open("x", encoding="utf-8") as handle:
        settings = {"data": Path(data).name, "source": identity, "chromosomes": splits,
                    "condition": condition, "precision": precision, "seed": seed,
                    "epochs": epochs, "patience": patience, "batch_size": batch_size,
                    "batch_unit": "2048-nt windows", "selection_metric": "pearson",
                    "optimizer": "AdamW", "loss": "SmoothL1", "weight_decay": 1e-4,
                    "initial_lr": 1e-4, "peak_lr": 3e-4, "final_lr": 1e-6,
                    "warmup_epochs": 3, "gradient_clip": 1.0}
        json.dump(settings, handle, indent=2)
        handle.write("\n")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = TOKKI().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    training = WindowDataset(data, "train", condition, cache_device)
    validation = WindowDataset(data, "validation", condition, cache_device)
    steps_per_epoch = math.ceil(len(training) / batch_size)
    step = 0
    best_pcc = -math.inf
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for tiles, observed in training.batches(batch_size, generator):
            tiles = tiles.to(device)
            observed = observed.to(device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, steps_per_epoch, epochs)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                fitted = model(tiles)
            profiles = fitted.float().reshape_as(observed)
            loss = F.smooth_l1_loss(profiles, observed)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, update {step}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            step += 1
            total_loss += loss.item() * len(observed)

        metrics = evaluate(model, validation, batch_size, device, precision)
        score = metrics["pearson"]
        if score is None:
            raise ValueError(f"Validation PCC is undefined at epoch {epoch}; check profile variation.")
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                  "training_loss": total_loss / len(training), "validation": metrics}
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")
        print(f"Epoch {epoch:02d}  train loss {record['training_loss']:.5f}  validation PCC {score:.5f}",
              flush=True)
        if score > best_pcc:
            best_pcc = score
            epochs_without_improvement = 0
            checkpoint = {"model": model.state_dict(), "epoch": epoch, "condition": condition,
                          "source": identity, "chromosomes": splits, "precision": precision, "batch_size": batch_size,
                          "selection_metric": "pearson", "validation": metrics}
            temporary = output / "best.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output / "best.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    del training, validation
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    test = WindowDataset(data, "test", condition, cache_device)
    metrics = evaluate(model, test, batch_size, device, precision)
    _write_json(output / "test.json", {"best_epoch": best["epoch"], "metrics": metrics})
    return metrics
