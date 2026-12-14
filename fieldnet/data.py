from pathlib import Path
from hashlib import sha256
from zlib import crc32
from functools import lru_cache
import sys, ctypes as ct, subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ebsd"
sys.path.insert(0, str(BASE))
from design import make

TEST = "in718 ti64 pure_fe e309l r3 ia noia".split()
OFFSETS = [f"{m}_{i}" for m in ("in718", "ti64") for i in range(1, 5)]
SHEETS = [f"{m}_{i}" for m in ("ia", "noia") for i in range(1, 5)]
DEVS = ["in100", "zrnb"]


@lru_cache(None)
def native():
    src = HERE / "patches.cpp"
    key = sha256(src.read_bytes() + (BASE / "net" / "route.cpp").read_bytes()).hexdigest()[:16]
    fn = HERE / "build" / f"patches_{key}.so"
    fn.parent.mkdir(exist_ok=True)
    if not fn.exists():
        subprocess.run(
            ["c++", "-std=c++17", "-O3", "-pthread", "-shared", "-fPIC", str(src), "-o", str(fn)],
            check=True,
        )
    f = ct.CDLL(str(fn)).patches
    f.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 9
    f.restype = None
    return f


def load(name, split="test", rep=0):
    d = dict(np.load(BASE / "cache" / f"{name}.npz"))
    if split == "test":
        assert name in TEST + OFFSETS + SHEETS
        mask = make(d["phase"].shape, 8, "mixed", crc32(name.encode()) * 100000 + 8000 + rep)
    else:
        assert name in DEVS
        sl = slice(0, 48) if split == "train" else slice(64, 80)
        for k in ("phase", "quat"):
            d[k] = d[k][sl]
        mask = make(
            d["phase"].shape,
            8,
            "mixed",
            81583 + rep + 100 * DEVS.index(name) + (1000 if split == "val" else 0),
        )
    return d, mask


def patches(d, m, rows, supervise=False):
    size = len(rows)
    rep = np.full((size, 4), -1, "i")
    grid = np.zeros((size, 9, 9, 9), "i1")
    dist = np.zeros((size, 4), "f")
    label = np.zeros((size, 7, 4), "i1") if supervise else None
    spacing = np.array(d["spacing"], "f", copy=True)
    spacing /= np.exp(np.mean(np.log(spacing)))
    args = [
        spacing,
        np.ascontiguousarray(rows, "i"),
        np.ascontiguousarray(m, "B"),
        np.ascontiguousarray(d["phase"], "i1"),
        np.ascontiguousarray(d["quat"], "f"),
        rep,
        grid,
        dist,
        label,
    ]
    native()(
        *m.shape, int(d["hex"]), 4, size, *[x.ctypes.data if x is not None else None for x in args]
    )
    assert (rep[:, 0] >= 0).all()
    return rep, grid, dist, label


def training():
    cache = HERE / "training"
    cache.mkdir(exist_ok=True)
    for split in ["val", "train"]:
        for rep in range(1 if split == "val" else 6):
            for k in DEVS:
                path = cache / f"{split}_{k}_{rep}.npz"
                if path.exists() and "phase" in np.load(path):
                    continue
                d, m = load(k, split, rep)
                rows = np.flatnonzero(~m)
                if split == "train":
                    rows = np.random.default_rng(81 + rep).choice(rows, 110000, replace=False)
                refs, grid, dist, y = patches(d, m, rows, True)
                competing = refs[:, 1] >= 0
                ph = d["phase"].ravel()
                invalid = (ph[refs] == 0) & (refs >= 0)
                np.savez(
                    path,
                    grid=grid[competing],
                    dist=dist[competing],
                    label=y[competing],
                    invalid=invalid[competing],
                    phase=ph[refs[competing]],
                    rows=rows[competing],
                )
                print(path.stem, competing.sum(), flush=True)


if __name__ == "__main__":
    training()
