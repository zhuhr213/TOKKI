"""Export peak-shaped intervals from the quick-start synthetic assay for the motif tutorial."""

import argparse
import csv
from pathlib import Path

import numpy as np

from tokki.sequence import read_native_tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/demo/K562.h5"))
    parser.add_argument("--output", type=Path, default=Path("data/demo/peaks.tsv"))
    args = parser.parse_args()
    header = ["peak_id", "chrom", "strand", "peak_start", "peak_end", "target_start",
              "owner_start", "owner_end", "sequence", "observed_log_ip"]
    with args.output.open("x", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        for window in range(4):
            codes, observed = read_native_tile(args.data, window=window, tile=3)
            center = int(np.argmax(observed))
            left = max(0, min(center - 24, 256 - 48))
            right = left + 48
            # Coordinates on a made-up chromosome keep demo loci distinct.
            target = 1024 * (window + 1)
            sequence = "".join("ACGTN"[base] for base in codes)
            profile = ",".join(str(value) for value in observed)
            writer.writerow([f"demo{window}", "synthetic", "+", target + left, target + right,
                             target, left, right, sequence, profile])


if __name__ == "__main__":
    main()
