import argparse

import numpy as np
import pandas as pd

if __package__:
    from .crystal import RESULTS, arrays, compare, data, edge, scale
    from .design import make
    from .net.route import reconstruct
    from .plane import sdf
else:
    from crystal import RESULTS, arrays, compare, data, edge, scale
    from design import make
    from net.route import reconstruct
    from plane import sdf
from zlib import crc32


def offset(k, d):
    return crc32(k.encode()) * 100000 + d * 1000


def zone(e, shape):
    a = ((e & 3) != 0).reshape(*shape, 3)
    z = a.any(-1)
    for j in range(3):
        z |= np.roll(a[..., j], 1, axis=j)
    return z.ravel()


def score(D, E, mask, idx, z):
    q, p, h = arrays(D)
    F = edge(D, idx)
    m = mask.ravel()
    assert m[idx].all() and np.all(idx[m] == np.where(m)[0])
    a = compare(q, p, h, idx)
    ok = p > 0
    miss = ok & ~m
    row = {
        "allerr": 1 - (a[ok] <= 10).mean(),
        "err": 1 - (a[miss] <= 10).mean(),
        "err5": 1 - (a[miss] <= 5).mean(),
        "err15": 1 - (a[miss] <= 15).mean(),
        "zone": 1 - (a[z & miss] <= 10).mean(),
        "phase_err": (p[idx[miss]] != p[miss]).mean(),
        "angle": np.nanmean(a[miss]),
        "invalid": (p == 0).mean(),
    }
    for key, b in [("H", 1), ("I", 2), ("S", 4), ("B", 3)]:
        A = (E & b) > 0
        C = (F & b) > 0
        row[key + "f1"] = 2 * (A & C).sum() / max(1, A.sum() + C.sum())
        for j, t in enumerate("zyx"):
            row[key + t] = C[:, j].mean() * scale(D)[j]
    return row, F


def maps(name, den=8, repeat=0, kind="mixed"):
    d = data(name)
    mask = make(d["phase"].shape, den, kind, offset(name, den) + repeat)
    predictions = reconstruct(d, mask)
    if kind == "plane":
        predictions["sdf"] = sdf(d, den)
    ref = edge(d)
    z = zone(ref, mask.shape)
    rows = []
    for method, ids in predictions.items():
        metrics, _ = score(d, ref, mask, ids, z)
        rows.append(
            dict(
                name=name,
                den=den,
                kind=kind,
                rep=repeat,
                method=method,
                sections=mask.any((1, 2)).sum(),
                **metrics,
            )
        )
        target = RESULTS / f"{kind}_b{den}_r{repeat}" / method
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / f"{name}.npy", ids)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--den", choices=[4, 8, 16], type=int, default=8)
    p.add_argument(
        "--kind", choices=["mixed", "plane", "lattice", "random", "stars"], default="mixed"
    )
    p.add_argument("--repeat", type=int, default=0)
    args = p.parse_args()
    rows = [row for k in args.names for row in maps(k, args.den, args.repeat, args.kind)]
    pd.DataFrame(rows).to_csv(
        RESULTS / f"{args.kind}_b{args.den}_r{args.repeat}" / "scores.csv", index=False
    )
