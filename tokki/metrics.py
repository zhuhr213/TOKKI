"""Global metrics across all test nucleotides in one assay."""
import math

import numpy as np


def _rank_lookup(values):
    """Assign each distinct value the average of the ranks tied at that value."""
    unique, counts = np.unique(values, return_counts=True)
    last_rank = np.cumsum(counts, dtype=np.int64)
    average_rank = last_rank - (counts - 1) / 2.0
    return unique, average_rank


def profile_metrics(prediction, target):
    """Compare stitched log-IP profiles. Every nucleotide has equal weight."""
    if prediction.shape != target.shape or prediction.ndim != 2 or prediction.size == 0:
        raise ValueError("Expected nonempty, equally shaped [windows, bases] arrays.")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite predicted or measured IP values.")
    predicted = prediction.reshape(-1)
    observed = target.reshape(-1)
    count = predicted.size
    mean_predicted = np.mean(predicted, dtype=np.float64)
    mean_observed = np.mean(observed, dtype=np.float64)
    predicted_values, predicted_ranks = _rank_lookup(predicted)
    observed_values, observed_ranks = _rank_lookup(observed)
    mean_rank = (count + 1) / 2.0

    # Small blocks keep the rank and float64 working arrays bounded on full assays.
    squared_predicted = squared_observed = cross_product = squared_error = 0.0
    rank_predicted = rank_observed = rank_product = 0.0
    for start in range(0, count, 1_000_000):
        stop = min(start + 1_000_000, count)
        p = predicted[start:stop].astype(np.float64)
        y = observed[start:stop].astype(np.float64)
        squared_error += np.sum((p - y) ** 2)
        pc = p - mean_predicted
        yc = y - mean_observed
        squared_predicted += np.sum(pc * pc)
        squared_observed += np.sum(yc * yc)
        cross_product += np.sum(pc * yc)

        rp = predicted_ranks[np.searchsorted(predicted_values, predicted[start:stop])] - mean_rank
        ry = observed_ranks[np.searchsorted(observed_values, observed[start:stop])] - mean_rank
        rank_predicted += np.sum(rp * rp)
        rank_observed += np.sum(ry * ry)
        rank_product += np.sum(rp * ry)

    pearson = spearman = None
    if squared_predicted > 0 and squared_observed > 0:
        pearson = float(cross_product / math.sqrt(squared_predicted * squared_observed))
    if rank_predicted > 0 and rank_observed > 0:
        spearman = float(rank_product / math.sqrt(rank_predicted * rank_observed))
    denominator = squared_predicted + squared_observed + count * (mean_predicted - mean_observed) ** 2
    concordance = float(2 * cross_product / denominator) if denominator > 0 else None
    return {"pearson": pearson, "spearman": spearman, "lins_ccc": concordance,
            "mse": float(squared_error / count), "samples": len(target)}
