"""Create two tiny synthetic eCLIP assays for the training and transfer examples."""

import argparse
from pathlib import Path

import h5py
import numpy as np


def write_assay(path, cell, seed):
    rng = np.random.default_rng(seed)
    splits = [("train", "chr2", 12), ("validation", "chr3", 4), ("test", "chr1", 4)]
    with h5py.File(path, "x") as h5:
        h5.attrs["schema_version"] = "diva-long-context-v1"
        h5.attrs["signal_transform"] = "none; loader log1p(mean(raw replicates))"
        h5.attrs["sequence_encoding"] = "A=0,C=1,G=2,T=3,N/other=4"
        h5.attrs["rbp"] = "DEMO"
        h5.attrs["cell"] = cell
        h5.attrs["encode"] = "ENCODE3"
        for name, chromosome, count in splits:
            group = h5.create_group(name)
            # 2,048 measured bases and 128 extra bases at either end.
            sequence = rng.integers(0, 4, (count, 2304), dtype=np.uint8)
            target = sequence[:, 128:-128]
            # A synthetic signal associated with G-rich patches. It is useful
            # for exercising the code and has no experimental interpretation.
            signals = []
            for row in target:
                density = np.convolve(row == 2, np.ones(9) / 9, mode="same")
                signals.append(3.0 * density ** 2)
            means = np.asarray(signals)[:, None, :]
            noise = rng.uniform(0.8, 1.2, size=(count, 2, 2048))
            group.create_dataset("sequence", data=sequence)
            group.create_dataset("ip_raw_replicates", data=(means * noise).astype("float32"))
            group.create_dataset("chrom", data=[chromosome] * count,
                                 dtype=h5py.string_dtype("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cells = [("K562", 21), ("HepG2", 22)]
    for cell, _ in cells:
        path = args.output / f"{cell}.h5"
        if path.exists():
            parser.error(f"{path} already exists. Use a fresh output directory.")
    for cell, seed in cells:
        path = args.output / f"{cell}.h5"
        write_assay(path, cell, seed)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
