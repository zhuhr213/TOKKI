"""Read an eCLIP assay once and tile each 2,048-nt profile in strand order."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .shuffle import shuffle_flanks


WINDOW_LENGTH = 2048
TILE_LENGTH = 256
TILES_PER_WINDOW = WINDOW_LENGTH // TILE_LENGTH
SPLITS = ("train", "validation", "test")
CONDITIONS = ("256-native", "512-native", "512-shuffled")
SHUFFLE_SEEDS = {"train": 42048, "validation": 42049, "test": 42050}


def chromosome_splits(path, splits=SPLITS):
    """Read chromosome names and check that the requested splits are disjoint."""
    chromosomes = {}
    seen = set()
    with h5py.File(path, "r") as source:
        for split in splits:
            group = source[split]
            if group["chrom"].shape != (len(group["sequence"]),):
                raise ValueError(f"Expected one chromosome name per {split} window.")
            names = set(group["chrom"].asstr()[:])
            if not names or "" in names:
                raise ValueError(f"Missing chromosome names in {split}.")
            overlap = seen.intersection(names)
            if overlap:
                raise ValueError(f"Chromosome overlap in {split}: {sorted(overlap)}")
            seen.update(names)
            chromosomes[split] = sorted(names)
    return chromosomes


def assay_identity(path):
    """Read optional metadata, or identify a published ENCODE phase/RBP/cell path."""
    path = Path(path)
    metadata = {}
    if path.parent.parent.parent.name in ("ENCODE3", "ENCODE4"):
        metadata = {"rbp": path.parent.parent.name, "cell": path.parent.name,
                    "encode": path.parent.parent.parent.name}
    with h5py.File(path, "r") as source:
        for key in ("rbp", "cell", "encode"):
            if key in source.attrs:
                value = source.attrs[key]
                metadata[key] = value.decode() if isinstance(value, bytes) else str(value)
        if "rbp" not in metadata and "config_json" in source.attrs:
            config = json.loads(source.attrs["config_json"])
            if config.get("rbp"):
                metadata["rbp"] = config["rbp"]
    return metadata


class WindowDataset:
    """A cached split. Each item is eight adjacent target tiles and one IP profile."""

    def __init__(self, path, split, condition, cache_device="cpu"):
        if split not in SPLITS or condition not in CONDITIONS:
            raise ValueError(f"Unknown split {split!r} or condition {condition!r}.")
        self.device = torch.device(cache_device)
        self.input_length = 256 if condition == "256-native" else 512
        context_span = WINDOW_LENGTH + self.input_length - TILE_LENGTH

        with h5py.File(path, "r") as source:
            transform = source.attrs.get("signal_transform")
            if isinstance(transform, bytes):
                transform = transform.decode()
            if transform is not None and transform != "none; loader log1p(mean(raw replicates))":
                raise ValueError("ip_raw_replicates must contain untransformed IP coverage in RPM.")
            sequence = source[split]["sequence"]
            coverage = source[split]["ip_raw_replicates"]
            if sequence.ndim != 2 or sequence.dtype != np.uint8:
                raise ValueError("Expected sequence as a uint8 [windows, length] array.")
            window_count, stored_length = sequence.shape
            if window_count == 0 or stored_length < context_span or (stored_length - context_span) % 2:
                raise ValueError(f"Cannot extract {context_span} centered bases for split {split}.")
            if (coverage.ndim != 3 or coverage.shape[0] != window_count or coverage.shape[1] < 1
                    or coverage.shape[2] != WINDOW_LENGTH or coverage.dtype.kind != "f"):
                raise ValueError("Expected floating-point IP coverage [windows, replicates, 2048].")

            offset = (stored_length - context_span) // 2
            labels = torch.empty((window_count, WINDOW_LENGTH), dtype=torch.float32, device=self.device)
            if condition == "512-shuffled":
                self.tiles = torch.empty((window_count, TILES_PER_WINDOW, self.input_length),
                                         dtype=torch.uint8, device=self.device)
            else:
                bases = torch.empty((window_count, context_span), dtype=torch.uint8, device=self.device)

            for start in range(0, window_count, 512):
                stop = min(start + 512, window_count)
                codes = sequence[start:stop, offset:offset + context_span]
                replicates = coverage[start:stop]
                if np.any(codes > 4):
                    raise ValueError(f"Unexpected nucleotide code in {split} rows {start} to {stop}.")
                if not np.isfinite(replicates).all() or np.any(replicates < 0):
                    raise ValueError(f"Invalid IP coverage in {split} rows {start} to {stop}.")
                mean_ip = np.mean(replicates, axis=1, dtype=np.float32)
                labels[start:stop].copy_(torch.from_numpy(mean_ip))
                if condition == "512-shuffled":
                    tiles = torch.from_numpy(codes).unfold(1, self.input_length, TILE_LENGTH)
                    flat_tiles = tiles.reshape(-1, self.input_length).numpy()
                    shuffled = shuffle_flanks(flat_tiles, start * TILES_PER_WINDOW, SHUFFLE_SEEDS[split])
                    self.tiles[start:stop].copy_(torch.from_numpy(shuffled).reshape_as(tiles))
                else:
                    bases[start:stop].copy_(torch.from_numpy(codes))

        if condition != "512-shuffled":
            self.tiles = bases.unfold(1, self.input_length, TILE_LENGTH)
        self.targets = labels.log1p_()

    def __len__(self):
        return len(self.targets)

    def batches(self, batch_size, generator=None):
        """Yield tile codes and stitched log-IP labels. Shuffle windows only for training."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        order = None
        if generator is not None:
            order = torch.randperm(len(self), generator=generator, device="cpu").to(self.device)
        for start in range(0, len(self), batch_size):
            rows = slice(start, start + batch_size)
            if order is not None:
                rows = order[rows]
            yield self.tiles[rows].reshape(-1, self.input_length), self.targets[rows]
