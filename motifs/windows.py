"""Select and match 10-base windows within individual eCLIP peaks."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import ceil

import numpy as np


@dataclass
class Window:
    tile: int
    center: int
    peak_offset: int
    parent_score: float
    core_start: int
    word: str


def candidate_windows(tile, index):
    """Enumerate complete 10-mers and locate each parent's best six-base core."""
    left, right = tile.roi
    centers = range(max(tile.owner_start, left + 4), min(tile.owner_end, right - 5))
    if tile.peak_end - tile.peak_start < 10:
        midpoint = (tile.owner_start + tile.owner_end - 2) // 2
        centers = [min(250, max(4, midpoint))]

    signal = tile.scores.astype(np.float64)
    six = np.lib.stride_tricks.sliding_window_view(signal, 6).sum(axis=1)
    ten = np.lib.stride_tricks.sliding_window_view(signal, 10).sum(axis=1)
    candidates = []
    for center in centers:
        start = center - 4
        if "N" in tile.sequence[start:start + 10]:
            continue
        original = start + int(np.argmax(six[start:start + 5]))
        best = original
        # First keep the original optimum; among strictly better neighbors
        # the first in strand order wins. The core must still overlap the peak.
        for offset in (-2, -1, 1, 2):
            other = original + offset
            if other < 0 or other + 6 > 256 or other >= right or other + 6 <= left:
                continue
            if six[other] > six[best] and "N" not in tile.sequence[other:other + 6]:
                best = other
        word = tile.sequence[best:best + 6]
        candidates.append(Window(index, center, tile.peak_offset(center), ten[start], best, word))
    return candidates


def foreground(windows):
    """Rank the peak's windows, then keep one winner per overlap component."""
    if not windows:
        return []
    if len({w.peak_offset for w in windows}) != len(windows):
        raise ValueError("Overlapping tiles assigned the same window center to a peak twice.")
    def rank(window):
        return (-window.parent_score, window.peak_offset)
    top = sorted(windows, key=rank)[:ceil(len(windows) / 5)]
    top.sort(key=lambda window: window.peak_offset)
    selected = []
    winner = top[0]
    previous = winner.peak_offset
    for window in top[1:]:
        if window.peak_offset - previous >= 10:
            selected.append(winner)
            winner = window
        elif rank(window) < rank(winner):
            winner = window
        previous = window.peak_offset
    return selected + [winner]


def stratum(window):
    """Match GC count of the reviewed core and distance from the target edge."""
    distance = min(window.center, 254 - window.center)
    edge = int(distance >= 16) + int(distance >= 64)
    return (window.word.count("G") + window.word.count("C")) * 3 + edge


def matched_controls(selected, candidates, assay):
    """Draw without replacement within each held-out tile and stratum."""
    tag = int.from_bytes(sha256(assay.encode()).digest()[:4], "big")
    selected_groups = defaultdict(list)
    for window in selected:
        selected_groups[(window.tile, stratum(window))].append(window)
    controls = []
    for tile in sorted({key[0] for key in selected_groups}):
        by_stratum = defaultdict(list)
        for window in candidates[tile]:
            by_stratum[stratum(window)].append(window)
        rng = np.random.default_rng([318321, tag, tile])
        for group in sorted(by_stratum):
            need = len(selected_groups[(tile, group)])
            if need:
                pool = by_stratum[group]
                draw = rng.choice(len(pool), need, replace=False)
                controls.extend(pool[i] for i in draw)
    return controls
