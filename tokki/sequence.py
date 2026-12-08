"""Handle one strand-oriented model input in notebooks or scripts."""

import numpy as np


def encode_sequence(sequence):
    """Encode a single 256- or 512-nt DNA/RNA string in input order, 5′ to 3′."""
    sequence = "".join(sequence.split()).upper().replace("U", "T")
    if len(sequence) not in (256, 512):
        raise ValueError(f"A TOKKI input has 256 or 512 bases; got {len(sequence)}.")
    codes = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
    unknown = set(sequence) - codes.keys()
    if unknown:
        raise ValueError(f"Expected A, C, G, T/U or N; found {sorted(unknown)}.")
    return np.array([codes[base] for base in sequence], dtype=np.uint8)


def read_native_tile(path, window=0, tile=3):
    """Read one test input and its measured 256-base log-IP profile from HDF5."""
    import h5py

    with h5py.File(path) as h5:
        group = h5["test"]
        rows = group["sequence"]
        if not 0 <= window < len(rows) or not 0 <= tile < 8:
            raise ValueError("Choose a valid test window and a tile from 0 through 7.")
        if rows.shape[1] < 2304 or rows.shape[1] % 2:
            raise ValueError("Native flanks require an even length of at least 2,304 nt.")
        start = 256 * tile
        left = (rows.shape[1] - 2048) // 2 + start - 128
        codes = rows[window, left:left + 512]
        replicates = group["ip_raw_replicates"][window, :, start:start + 256]
    return codes, np.log1p(replicates.mean(axis=0, dtype=np.float32))
