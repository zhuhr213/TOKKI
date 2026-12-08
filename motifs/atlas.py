"""Adjust enrichment tests across assays and rebuild curated motif logos."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def adjust_enrichment(rows):
    """Apply Benjamini–Hochberg correction in log space across all valid tests."""
    tested = [row for row in rows if row["log10_p"] != "NA"]
    tested.sort(key=lambda row: float(row["log10_p"]))
    log_q = 0.0
    for index in reversed(range(len(tested))):
        row = tested[index]
        log_p = float(row["log10_p"])
        log_q = min(log_q, log_p + np.log10(len(tested) / (index + 1)))
        row["log10_q"] = log_q
        positive = int(row["foreground_peaks"]) > int(row["background_peaks"])
        row["enriched"] = positive and log_q < np.log10(0.05)


def collect_families(root):
    paths = sorted(root.glob("*/discovery_families.tsv"))
    if not paths:
        raise ValueError("Expected one subdirectory per assay with discovery_families.tsv.")
    rows = []
    for path in paths:
        for row in read_rows(path):
            row["assay"] = path.parent.name
            row["log10_q"] = "NA"
            row["enriched"] = False
            rows.append(row)
    adjust_enrichment(rows)
    return rows


def representative_matrices(records, root):
    """Average assay matrices within cell, then give each biosample equal weight."""
    selected = [row for row in records if row["figure_label"]]
    needed = defaultdict(dict)
    for row in selected:
        assay = row["assay"]
        if Path(assay).name != assay or assay in (".", ".."):
            raise ValueError(f"Invalid assay name {assay!r}.")
        scope = "discovery"
        family_id = row["discovery_id"]
        if row["evidence"] == "reference_only":
            scope = "descriptive"
            family_id = row["display_id"]
        prefix = assay.replace("__", "_")
        kind = "disc" if scope == "discovery" else "desc"
        family = family_id.removeprefix(f"{prefix}_{kind}_shift1_M")
        if not family.isdigit() or int(family) in needed[assay, scope]:
            raise ValueError(f"Unknown or repeated family in membership file: {family_id}")
        needed[assay, scope][int(family)] = row

    cells = defaultdict(lambda: defaultdict(list))
    for (assay, scope), families in sorted(needed.items()):
        counts = defaultdict(dict)
        for row in read_rows(root / assay / f"{scope}_matrices.tsv"):
            family = int(row["family"])
            if family in families:
                position = int(row["position"])
                counts[family][position] = [float(row[base]) for base in "ACGU"]
        for family, member in families.items():
            values = counts[family]
            if set(values) != set(range(1, 7)):
                raise ValueError(f"Missing positions for {assay} {scope} family {family}.")
            matrix = np.array([values[p] for p in range(1, 7)])
            consensus = "".join("ACGU"[base] for base in matrix.argmax(axis=1))
            if consensus != member["consensus"]:
                raise ValueError(f"Consensus disagrees for {assay} {scope} family {family}.")
            cells[member["figure_label"]][member["cell"]].append(matrix)

    for label, members in sorted(cells.items()):
        cell_means = [np.mean(matrices, axis=0) for matrices in members.values()]
        pooled = np.mean(cell_means, axis=0)
        for position, probabilities in enumerate(pooled, 1):
            yield [label, position, *probabilities]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True,
                        help="Directory containing one extraction subdirectory per assay (named by --assay).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--membership", type=Path,
                        help="Optional Figure 6 figure_membership.tsv for the published atlas groups.")
    args = parser.parse_args()
    rows = collect_families(args.runs)
    args.output.mkdir(parents=True, exist_ok=True)
    if rows:
        columns = ["assay"] + [k for k in rows[0] if k != "assay"]
    else:
        columns = ["assay", "family", "log10_p", "log10_q", "enriched"]
    with (args.output / "joint_enrichment.tsv").open("w", newline="") as out:
        writer = csv.DictWriter(out, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.membership:
        matrices = list(representative_matrices(read_rows(args.membership), args.runs))
        with (args.output / "representative_matrices.tsv").open("w", newline="") as out:
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")
            writer.writerow(["figure_label", "position", "A", "C", "G", "U"])
            writer.writerows(matrices)


if __name__ == "__main__":
    main()
