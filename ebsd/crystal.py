from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation as R

BASE = Path(__file__).resolve().parent
CACHE = BASE / "cache"
RESULTS = BASE / "results"


def data(k):
    with np.load(CACHE / (k + ".npz")) as f:
        d = dict(f)
    d["hex"] = int(d["hex"])
    return d


@njit(cache=True)
def rel(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return (
        w * v + x * i + y * j + z * k,
        w * i - x * v - y * k + z * j,
        w * j + x * k - y * v - z * i,
        w * k - x * j + y * i - z * v,
    )


@njit(cache=True)
def cosines(r, h):
    w, x, y, z = abs(r[0]), abs(r[1]), abs(r[2]), abs(r[3])
    if h:
        return max(
            w,
            z,
            0.8660254037844386 * max(w, z) + 0.5 * min(w, z),
            x,
            y,
            0.8660254037844386 * max(x, y) + 0.5 * min(x, y),
        )
    return max(
        w, x, y, z, (w + x + y + z) / 2, max(w + x, y + z, max(w, x) + max(y, z)) / np.sqrt(2)
    )


@njit(cache=True)
def twin(r):
    c = 0.0
    for u in (-1, 1):
        for v in (-1, 1):
            a = (np.sqrt(0.75), 1 / np.sqrt(12.0), u / np.sqrt(12.0), v / np.sqrt(12.0))
            c = max(c, cosines(rel(a, r), False))
    return c


@njit(cache=True)
def degrees(c):
    return np.arccos(min(c, 1.0)) * 360 / np.pi


@njit(cache=True)
def compare(q, p, h, out):
    a = np.full(len(out), np.nan)
    for i, j in enumerate(out):
        if p[i] > 0 and p[i] == p[j]:
            a[i] = degrees(cosines(rel(q[i], q[j]), p[i] == h))
    return a


@njit(cache=True)
def marks(q, p, h, shape, ids):
    E = np.zeros((len(ids), 3), np.uint8)
    for d, step in enumerate((shape[1] * shape[2], shape[2], 1)):
        for i in range(len(ids)):
            if i // step % shape[d] == shape[d] - 1:
                continue
            j, k = ids[i], ids[i + step]
            if min(p[j], p[k]) == 0:
                continue
            b = 128
            if p[j] != p[k]:
                b += 2
            elif j != k:
                r = rel(q[j], q[k])
                a = degrees(cosines(r, p[j] == h))
                if a >= 10:
                    b += 8
                if a >= 15:
                    b += 1
                if a >= 20:
                    b += 16
                if a >= 51 and p[j] != h:
                    t = degrees(twin(r))
                    if t <= 5:
                        b += 4
                    if t <= 3:
                        b += 32
                    if t <= 15 / np.sqrt(3):
                        b += 64
            E[i, d] = b
    return E


def arrays(D):
    q = D["quat"].reshape(-1, 4).astype("d")
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q, D["phase"].ravel(), D["hex"]


def scale(D):
    n = np.array(D["phase"].shape)
    return n / (n - 1) / D["spacing"]


def edge(D, idx=None):
    if idx is None:
        idx = np.arange(D["phase"].size, dtype=np.int32)
    return marks(*arrays(D), D["phase"].shape, idx)


def verify():
    rng = np.random.default_rng(814)
    q = R.random(2048, random_state=rng).as_quat(scalar_first=True)
    C = R.create_group("O")
    S = R.from_rotvec(np.ones(3) * np.pi / 3 / np.sqrt(3))
    Q = np.concatenate([(x * S * C).as_quat(scalar_first=True) for x in C])
    for label, M, y in [("S3", Q, [twin(tuple(x)) for x in q])] + [
        (g, R.create_group(g).as_quat(scalar_first=True), [cosines(tuple(x), g == "D6") for x in q])
        for g in ["O", "D6"]
    ]:
        err = np.max(abs(np.abs(q @ M.T).max(1) - y))
        print(label, err)
        assert err < 2e-15


if __name__ == "__main__":
    verify()
    for f in sorted(CACHE.glob("*.npz")):
        d = data(f.stem)
        E = edge(d)
        print(f.stem, [np.round(((E & b) > 0).mean(0) * scale(d), 5) for b in (1, 2, 4)])
