"""Read strand-oriented peak tiles and divide independent loci between folds."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby

import numpy as np


@dataclass
class Tile:
    peak: str
    chrom: str
    strand: str
    peak_start: int
    peak_end: int
    target_start: int
    owner_start: int
    owner_end: int
    sequence: str
    scores: np.ndarray

    @property
    def roi(self):
        """Peak intersection with the 256-base target, in strand order."""
        left = self.peak_start - self.target_start
        right = self.peak_end - self.target_start
        if self.strand == "-":
            left, right = 256 - right, 256 - left
        return max(0, left), min(256, right)

    def peak_offset(self, center):
        if self.strand == "+":
            return self.target_start + center - self.peak_start
        return self.peak_end - (self.target_start + 256) + center

    def check(self):
        left, right = self.roi
        if self.strand not in ("+", "-") or not 0 <= left <= self.owner_start < self.owner_end <= right <= 256:
            raise ValueError(f"Check strand, target and peak coordinates for {self.peak}.")
        if len(self.sequence) != 256 or set(self.sequence) - set("ACGUN"):
            raise ValueError(f"Invalid target sequence for {self.peak}.")
        if self.scores.shape != (256,) or not np.isfinite(self.scores).all():
            raise ValueError(f"Expected 256 finite scores for {self.peak}.")


def read_archive(path):
    """Read one assay's saved peak-centered integrated gradients."""
    keys = ("peak_id", "chrom", "strand", "peak_start", "peak_end", "target_start",
            "owner_start", "owner_end", "seq", "ig_peak")
    with np.load(path, allow_pickle=False) as archive:
        if "complete" in archive and not archive["complete"].all():
            raise ValueError("The archive contains unconverged attributions.")
        arrays = [archive[key] for key in keys]
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("All arrays must contain the same number of tiles.")
    tiles = []
    for name, chrom, strand, start, end, target, left, right, codes, scores in zip(*arrays):
        if not np.issubdtype(codes.dtype, np.integer) or np.any((codes < 0) | (codes > 4)):
            raise ValueError(f"Invalid sequence codes for {name}.")
        sequence = "".join("ACGUN"[base] for base in codes)
        tile = Tile(str(name), str(chrom), str(strand), int(start), int(end), int(target),
                    int(left), int(right), sequence, scores)
        tile.check()
        tiles.append(tile)
    return tiles


def readout_start(tile, profile):
    """Locate the 10-base observed peak, breaking ties toward its midpoint."""
    left, right = tile.roi
    centers = np.arange(max(left + 4, tile.owner_start), min(right - 5, tile.owner_end))
    midpoint = (tile.owner_start + tile.owner_end - 2) / 2
    if len(centers) == 0:
        return int(np.clip(np.floor(midpoint), 4, 250)) - 4
    windows = np.lib.stride_tricks.sliding_window_view(profile, 10)
    means = windows[centers - 4].mean(axis=1)
    best = centers[np.isclose(means, means.max(), atol=1e-10, rtol=0)]
    return int(best[np.argmin(abs(best - midpoint))]) - 4


def attribute_table(path, checkpoint, device):
    """Compute target IG for native 512-base inputs with measured IP profiles."""
    from tokki.model import load_model
    import torch
    from .attribution import integrated_gradients

    model = load_model(checkpoint, device=device, expected_condition="512-native").float().eval()
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    tiles = []
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            sequence = row["sequence"].upper().replace("T", "U")
            profile = np.array(row["observed_log_ip"].split(","), dtype=float)
            if len(sequence) != 512 or set(sequence) - set("ACGUN"):
                raise ValueError("Expected 512 strand-oriented A/C/G/T/U/N bases.")
            if profile.shape != (256,) or not np.all(np.isfinite(profile)):
                raise ValueError("observed_log_ip must contain 256 finite values.")
            tile = Tile(row["peak_id"], row["chrom"], row["strand"],
                        int(row["peak_start"]), int(row["peak_end"]), int(row["target_start"]),
                        int(row["owner_start"]), int(row["owner_end"]), sequence[128:384],
                        np.zeros(256))
            tile.check()
            start = readout_start(tile, profile)
            codes = np.array(["ACGUN".index(base) for base in sequence])
            tile.scores, _ = integrated_gradients(model, codes, start, start + 10)
            tiles.append(tile)
    return tiles


def split_loci(tiles):
    """Split overlapping native-input spans together, irrespective of strand."""
    spans = {}
    identities = {}
    for tile in tiles:
        identity = (tile.chrom, tile.peak_start, tile.peak_end, tile.strand)
        if tile.peak in identities and identities[tile.peak] != identity:
            raise ValueError(f"Peak ID reused for different loci: {tile.peak}")
        identities[tile.peak] = identity
        start, end = tile.target_start - 128, tile.target_start + 384
        if tile.peak in spans:
            _, old_start, old_end = spans[tile.peak]
            start, end = min(start, old_start), max(end, old_end)
        spans[tile.peak] = (tile.chrom, start, end)

    entries = sorted((chrom, left, right, peak) for peak, (chrom, left, right) in spans.items())
    result = {}
    for chrom, group in groupby(entries, key=lambda entry: entry[0]):
        intervals = list(group)
        first = 0
        while first < len(intervals):
            _, start, end, _ = intervals[first]
            next_interval = first + 1
            while next_interval < len(intervals) and intervals[next_interval][1] < end:
                end = max(end, intervals[next_interval][2])
                next_interval += 1
            block = f"{chrom}|{start}|{end}"
            fold = sha256(f"TOKKI-local-v1|{block}".encode()).digest()[0] % 2
            for _, _, _, peak in intervals[first:next_interval]:
                result[peak] = (fold, block)
            first = next_interval
    return result
