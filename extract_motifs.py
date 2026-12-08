"""Discover and evaluate six-base motif families for one RBP assay."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from motifs.families import BASES, block_test, count_positions, distinct_peaks, fit_families
from motifs.peaks import attribute_table, read_archive, split_loci
from motifs.windows import candidate_windows, foreground, matched_controls


def write_table(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def run(tiles, assay, output):
    splits = split_loci(tiles)
    candidates = []
    per_peak = defaultdict(list)
    for index, tile in enumerate(tiles):
        windows = candidate_windows(tile, index)
        per_peak[tile.peak].extend(windows)
        candidates.append(windows)

    selected = []
    for windows in per_peak.values():
        selected.extend(foreground(windows))
    discovery = []
    evaluation = []
    for window in selected:
        fold, _ = splits[tiles[window.tile].peak]
        if fold == 0:
            discovery.append(window)
        else:
            evaluation.append(window)
    n_heldout = sum(fold == 1 for fold, _ in splits.values())

    # The first four assays in the atlas used a seed based on RBP and cell.
    pilot = {"QKI__K562", "QKI__HepG2", "RBFOX2__K562", "RBFOX2__HepG2"}
    seed_name = assay.removesuffix("__ENCODE3")
    if seed_name not in pilot:
        seed_name = assay
    controls = matched_controls(evaluation, candidates, seed_name)
    del candidates, per_peak

    output.mkdir(parents=True, exist_ok=True)
    loci = ((peak, block, "discovery" if fold == 0 else "evaluation")
            for peak, (fold, block) in splits.items())
    write_table(output / "loci.tsv", ["peak_id", "locus_block", "fold"], loci)
    window_header = ["peak_id", "tile_index", "center_in_target", "peak_offset", "parent_ig",
                     "core_start_in_target", "core"]
    for name, windows in (("seqlets", selected), ("matched_controls", controls)):
        rows = ((tiles[w.tile].peak, w.tile, w.center, w.peak_offset, w.parent_score,
                 w.core_start, w.word) for w in windows)
        write_table(output / f"{name}.tsv", window_header, rows)

    words = {w.word for w in selected + controls}
    for scope, fit in (("discovery", discovery), ("descriptive", selected)):
        seeds, classifier = fit_families(fit, words)
        counts, support = count_positions(fit, tiles, classifier)
        fg = distinct_peaks(evaluation, tiles, classifier)
        bg = distinct_peaks(controls, tiles, classifier)
        matrices, families = [], []
        for rank, seed in enumerate(seeds, 1):
            matrix = counts[seed]
            consensus = "".join(BASES[j] for j in matrix.argmax(axis=1))
            families.append([rank, seed, consensus, support[seed]])
            if scope == "discovery":
                pos, neg, log_p = block_test(fg[seed], bg[seed], splits)
                families[-1].extend([n_heldout, len(fg[seed]), len(bg[seed]), pos, neg,
                                     log_p if n_heldout else "NA"])
            for position, row in enumerate(matrix, 1):
                depth = row.sum()
                probabilities = row / depth if depth > 0 else ["NA"] * 4
                matrices.append([rank, seed, position, *row, *probabilities])
        summary = ["family", "seed", "consensus", "fit_peaks"]
        if scope == "discovery":
            summary += ["evaluation_peaks", "foreground_peaks", "background_peaks",
                        "positive_blocks", "negative_blocks", "log10_p"]
        write_table(output / f"{scope}_families.tsv", summary, families)
        write_table(output / f"{scope}_matrices.tsv",
                    ["family", "seed", "position", "count_A", "count_C", "count_G",
                     "count_U", "A", "C", "G", "U"], matrices)
    print(f"{assay}: {len(splits)} peaks, {n_heldout} held out, {len(selected)} selected windows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--attributions", type=Path, help="Precomputed peak-IG archive (.npz).")
    source.add_argument("--peaks", type=Path, help="Strand-oriented peak tiles and observed log-IP (TSV).")
    parser.add_argument("--checkpoint", type=Path, help="Native-flank TOKKI checkpoint, required with --peaks.")
    parser.add_argument("--device", default="cpu", help="Device for integrated gradients, e.g. cuda:0.")
    parser.add_argument("--assay", required=True, help="RBP__CELL__ENCODE_RELEASE identifier.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.peaks:
        if args.checkpoint is None:
            parser.error("--peaks requires --checkpoint.")
        tiles = attribute_table(args.peaks, args.checkpoint, args.device)
    else:
        if args.checkpoint is not None:
            parser.error("--checkpoint applies to --peaks only.")
        tiles = read_archive(args.attributions)
    run(tiles, args.assay, args.output)


if __name__ == "__main__":
    main()
