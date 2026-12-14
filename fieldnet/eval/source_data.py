import hashlib
import sys
from pathlib import Path
from zlib import crc32

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FACETS = ROOT / "ebsd"
sys.path.insert(0, str(FACETS))
import numpy as np
from design import make

CENTRAL = ("in718", "ti64", "pure_fe", "e309l", "r3", "ia", "noia")
OFFSETS = tuple(f"{name}_{i}" for name in ("in718", "ti64") for i in range(1, 5))
VOLUMES = CENTRAL + OFFSETS


def read_window(name, repeat=0, den=8):
    with np.load(FACETS / "cache" / f"{name}.npz") as f:
        data = {k: f[k] for k in ("phase", "quat", "hex", "spacing")}
    data["hex"] = int(data["hex"])
    seed = crc32(name.encode()) * 100000 + 1000 * den + repeat
    mask = make(data["phase"].shape, den, "mixed", seed)
    assert mask.size == 80 * 96 * 96 and mask.sum() * den == mask.size
    return data, mask


def checksum(arr):
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()
