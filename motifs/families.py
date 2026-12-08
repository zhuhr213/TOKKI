"""Group six-base cores and estimate one position probability matrix per family."""

from collections import Counter, defaultdict

import numpy as np
from scipy import special
from scipy.stats import binom

BASES = "ACGU"


def neighboring_seeds(word):
    """Map compatible seeds to the offset of the word in the seed alignment."""
    shifts = {word: 0}
    for base in BASES:
        shifts.setdefault(word[1:] + base, -1)
    for base in BASES:
        shifts.setdefault(base + word[:-1], 1)
    for position in range(6):
        for base in BASES:
            seed = word[:position] + base + word[position + 1:]
            shifts.setdefault(seed, 0)
    return shifts


def choose_family(word, size):
    neighbors = neighboring_seeds(word)
    candidates = [seed for seed in neighbors if seed in size]
    if not candidates:
        return None, 0
    seed = min(candidates, key=lambda seed: (-size[seed], seed))
    return seed, neighbors[seed]


def fit_families(fit, score_words):
    """Assign the frequent words first, then classify unseen evaluation words."""
    frequency = Counter(window.word for window in fit)
    size = {}
    classifier = {}
    for word in sorted(frequency, key=lambda word: (-frequency[word], word)):
        seed, shift = choose_family(word, size)
        if seed is None:
            seed = word
            size[seed] = 0
        size[seed] += frequency[word]
        classifier[word] = (seed, shift)
    for word in score_words:
        if word not in classifier:
            classifier[word] = choose_family(word, size)
    ranked_seeds = sorted(size, key=lambda seed: (-size[seed], seed))
    return ranked_seeds, classifier


def count_positions(windows, tiles, classifier):
    """Use one aligned core per peak per family; omit gaps from column totals."""
    best = {}
    for window in windows:
        family, _ = classifier[window.word]
        key = (family, tiles[window.tile].peak)
        previous = best.get(key)
        if previous is None or (-window.parent_score, window.peak_offset) < (-previous.parent_score, previous.peak_offset):
            best[key] = window

    counts = defaultdict(lambda: np.zeros((6, 4), dtype=int))
    support = Counter()
    for (family, peak), window in best.items():
        support[family] += 1
        shift = classifier[window.word][1]
        for index, base in enumerate(window.word):
            aligned = index + shift
            if 0 <= aligned < 6:
                counts[family][aligned, BASES.index(base)] += 1
    return counts, support


def distinct_peaks(windows, tiles, classifier):
    peaks = defaultdict(set)
    for window in windows:
        family, _ = classifier[window.word]
        if family is not None:
            peaks[family].add(tiles[window.tile].peak)
    return peaks


def block_test(foreground, background, splits):
    """One-sided exact sign test on paired differences in independent loci."""
    differences = Counter()
    for peak in foreground:
        differences[splits[peak][1]] += 1
    for peak in background:
        differences[splits[peak][1]] -= 1
    positive = sum(value > 0 for value in differences.values())
    negative = sum(value < 0 for value in differences.values())
    if not positive:
        return positive, negative, 0.0
    n = positive + negative
    p = binom.sf(positive - 1, n, 0.5)
    if p > 1.e-300:
        return positive, negative, float(np.log10(p))
    # The binomial tail can fall below the smallest representable float.
    k = np.arange(positive, n + 1)
    log_mass = special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1) - n * np.log(2)
    return positive, negative, float(special.logsumexp(log_mass) / np.log(10))
