import ctypes as ct
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
METHODS = ("nearest", "kernel")
BANDWIDTH = 0.25
WORKERS = -1


@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "route.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-pthread",
                "-O3",
                "-fPIC",
                "-shared",
                ROOT / "route.cpp",
                "-o",
                out,
            ],
            check=True,
        )
        run = ct.CDLL(str(out)).gaussian
        run.restype = None
        run.argtypes = [ct.c_int, ct.c_int, ct.c_float] + [ct.c_void_p] * 6
        return run


def ptr(arr):
    if arr is None:
        return None
    assert arr.flags.c_contiguous
    return arr.ctypes.data_as(ct.c_void_p)


def neighbors(mask, spacing, rows, k=32):
    ids = np.flatnonzero(mask)
    assert len(ids) >= k
    spacing = np.array(spacing) / np.min(spacing)

    def points(i):
        return np.ascontiguousarray(np.stack(np.unravel_index(i, mask.shape), 1) * spacing)

    sites, queries = points(ids), points(rows)

    tree = cKDTree(sites)
    ix = tree.query(queries + np.sqrt([2.0, 3.0, 5.0]) * 1.0e-7, k=k, workers=WORKERS)[1]
    return ids, np.asarray(ix, np.int64), sites.astype("f"), queries.astype("f")


def values(data, ids):
    return (
        np.asarray(data["quat"].reshape(-1, 4)[ids], np.float32),
        np.asarray(data["phase"].reshape(-1)[ids], np.int8),
    )


def reconstruct(data, mask, methods=METHODS):
    if not methods or not set(methods).issubset(METHODS):
        raise ValueError(methods)
    assert mask.dtype == bool
    rows = np.flatnonzero(~mask)
    k = 32 if "kernel" in methods else 1
    ids, ix, sites, queries = neighbors(mask, data["spacing"], rows, k)
    result = {m: np.arange(mask.size, dtype="i4") for m in methods}
    if "nearest" in methods:
        result["nearest"][rows] = ids[ix if k == 1 else ix[:, 0]]
    if "kernel" in methods:
        labels = np.empty(len(rows), dtype="i4")
        arrays = [ix, sites, queries, *values(data, ids), labels]
        native()(len(rows), int(data["hex"]), BANDWIDTH, *map(ptr, arrays))
        result["kernel"][rows] = ids[labels]
    return result
