"""Shuffle each 128-nt flank independently, retaining its dinucleotide counts."""
import ctypes
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _shuffle_library():
    """Compile the small control-data helper once per process on Linux or macOS."""
    compiler = shutil.which("c++")
    if compiler is None:
        raise RuntimeError("The shuffled control requires a C++ compiler (c++).")
    source = Path(__file__).with_name("shuffle.cpp")
    link_flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory(prefix="tokki-") as directory:
        library_path = Path(directory) / "shuffle.so"
        subprocess.run([compiler, "-std=c++17", "-O3", link_flag, "-fPIC",
                        str(source), "-o", str(library_path)], check=True)
        library = ctypes.CDLL(str(library_path))
    library.shuffle_tiles.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                                      ctypes.c_uint64, ctypes.c_uint64]
    library.shuffle_tiles.restype = None
    return library


def shuffle_flanks(tiles, first_tile, seed):
    """Return shuffled copies of consecutive tiles from one split, in source order."""
    if tiles.ndim != 2 or tiles.shape[1] != 512 or tiles.dtype != np.uint8:
        raise ValueError("Expected a uint8 array of 512-nt tiles.")
    if np.any(tiles > 4):
        raise ValueError("Nucleotide codes must be in the range 0 to 4.")
    if first_tile < 0 or first_tile + len(tiles) > 2**64 or not 0 <= seed < 2**64:
        raise ValueError("Tile indices and shuffle seed must fit in 64 unsigned bits.")
    result = tiles.copy(order="C")
    pointer = result.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    _shuffle_library().shuffle_tiles(pointer, len(tiles), first_tile, seed)
    return result
