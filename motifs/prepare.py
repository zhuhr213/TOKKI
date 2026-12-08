"""Build native input tiles from strand-specific peaks and replicate IP tracks."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from contextlib import ExitStack
import csv
import gzip
from pathlib import Path

import numpy as np


def read_bed(path, chromosomes):
    grouped = defaultdict(set)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip().split("\t")
            if len(fields) < 6:
                raise ValueError(f"Expected BED6 records in {path}.")
            chrom, strand = fields[0], fields[5]
            if chrom not in chromosomes:
                continue
            start, end = int(fields[1]), int(fields[2])
            if strand not in ("+", "-") or not 0 <= start < end:
                raise ValueError(f"Invalid BED location: {line.strip()}")
            grouped[chrom, strand].add((start, end))
    return grouped


def merge_overlaps(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def shared_intervals(first, second):
    first = merge_overlaps(first)
    second = merge_overlaps(second)
    overlaps = []
    i, j = 0, 0
    while i < len(first) and j < len(second):
        left = max(first[i][0], second[j][0])
        right = min(first[i][1], second[j][1])
        if left < right:
            overlaps.append((left, right))
        end_first, end_second = first[i][1], second[j][1]
        if end_first <= end_second:
            i += 1
        if end_second <= end_first:
            j += 1
    return merge_overlaps(overlaps)


def supported_peaks(idr, replicate_one, replicate_two, chromosomes):
    for chrom in chromosomes:
        peaks = []
        for strand in ("+", "-"):
            key = (chrom, strand)
            official = idr[key]
            peaks.extend((start, end, strand) for start, end in official)
            # Keep the original IDR boundaries even when a replicate overlap
            # intersects two different IDR calls.
            union = merge_overlaps(official)
            starts = [start for start, _ in union]
            for left, right in shared_intervals(replicate_one[key], replicate_two[key]):
                previous = bisect_left(starts, right) - 1
                if previous < 0 or union[previous][1] <= left:
                    peaks.append((left, right, strand))
        for start, end, strand in sorted(peaks):
            yield chrom, start, end, strand


def peak_rows(peak, fasta, tracks):
    chrom, start, end, strand = peak
    size = end - start
    blocks = 1 if size <= 248 else (size + 239) // 240
    length = fasta.get_reference_length(chrom)
    if end > length or any(track.chroms(chrom) != length for track in tracks[strand]):
        raise ValueError(f"Coordinates or reference lengths disagree at {chrom}:{start}-{end}.")
    for block in range(blocks):
        left = block * size // blocks
        right = (block + 1) * size // blocks
        offset = (left + right - 256) // 2
        target = start + offset if strand == "+" else end - offset - 256
        input_start, input_end = target - 128, target + 384
        first, last = max(0, input_start), min(length, input_end)
        text = fasta.fetch(chrom, first, last).upper()
        text = "".join(base if base in "ACGT" else "N" for base in text)
        sequence = "N" * (first - input_start) + text + "N" * (input_end - last)
        values = []
        for track in tracks[strand]:
            signal = track.values(chrom, first, last, numpy=True)
            coverage = np.abs(np.nan_to_num(signal, nan=0))
            values.append(np.pad(coverage, (first - input_start, input_end - last)))
        profile = np.log1p(np.mean(values, axis=0, dtype=np.float64))
        if strand == "-":
            sequence = sequence.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
            profile = profile[::-1]
        observed = ",".join(str(x) for x in profile[128:384])
        yield (f"{chrom}:{start}-{end}:{strand}", chrom, strand, start, end, target,
               left - offset, right - offset, sequence, observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idr", type=Path, required=True, help="Strand-specific IDR peaks (BED6).")
    parser.add_argument("--replicate-peaks", type=Path, nargs=2, required=True, metavar=("REP1", "REP2"))
    parser.add_argument("--fasta", type=Path, required=True, help="Indexed reference genome (FASTA).")
    parser.add_argument("--plus-ip", type=Path, required=True, nargs=2, metavar=("REP1_BW", "REP2_BW"))
    parser.add_argument("--minus-ip", type=Path, required=True, nargs=2, metavar=("REP1_BW", "REP2_BW"))
    parser.add_argument("--chromosomes", nargs="+", default=["chr1", "chr8", "chr15"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import pyBigWig
    import pysam

    sources = [read_bed(path, args.chromosomes) for path in [args.idr, *args.replicate_peaks]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        fasta = stack.enter_context(pysam.FastaFile(str(args.fasta)))
        tracks = {}
        for strand, paths in (("+", args.plus_ip), ("-", args.minus_ip)):
            tracks[strand] = [stack.enter_context(pyBigWig.open(str(path))) for path in paths]
        stream = stack.enter_context(args.output.open("w", newline=""))
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["peak_id", "chrom", "strand", "peak_start", "peak_end", "target_start",
                         "owner_start", "owner_end", "sequence", "observed_log_ip"])
        for peak in supported_peaks(*sources, args.chromosomes):
            writer.writerows(peak_rows(peak, fasta, tracks))


if __name__ == "__main__":
    main()
