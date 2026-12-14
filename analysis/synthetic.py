from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "fieldnet"), str(HERE.parent / "ebsd")]

from design import make
from net.route import neighbors
from predict import getnet, infer


def fieldnet(net, positive, offsets, radius):
    n = len(positive)
    valid = np.max(np.abs(offsets), axis=2) <= 4
    assert valid[:, 0].all()
    slots = 364 + offsets @ np.array([81, 9, 1])
    same = positive == positive[:, :1]
    grid = np.zeros((n, 729), "i1")
    i, j = np.nonzero(valid)
    grid[i, slots[i, j]] = np.where(same[i, j], 1, 2)
    dist = np.zeros((n, 4), "f")
    dist[:, 0] = radius[:, 0]
    other = (~same) & valid
    keep = other.any(axis=1)
    dist[keep, 1] = radius[keep, other[keep].argmax(1)]
    phase = np.ones((keep.sum(), 4), dtype="i1")
    scores = infer(net, grid[keep].reshape(-1, 9, 9, 9), dist[keep], phase,
                   np.zeros(3), next(net.parameters()).device)
    prediction = positive[:, 0].copy()
    prediction[keep] ^= scores[:, 0].argmax(1).astype(bool)
    return prediction


def main():
    net = getnet("field61", torch.get_default_device())
    n = 20000
    rng = np.random.default_rng(1107)
    mask = make((80, 96, 96), 8, "mixed", 811)
    ids = rng.choice(np.flatnonzero(~mask), n, replace=False)
    _, near, sites, query = neighbors(mask, np.ones(3), ids)
    offsets = (sites[near] - query[:, None]).astype(int)
    radius = np.linalg.norm(offsets, axis=2)
    x = offsets / radius[:, -1:, None]
    r2 = (x * x).sum(-1)
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    z = (x * normal[:, None]).sum(-1)
    tangent_sq = (r2 - z**2).clip(0)
    sign = rng.choice([-1, 1], n)
    b = rng.uniform(-.35, .35, n)
    target = b <= 0
    vote = np.exp(-r2 / (2 * .25**2))
    w = np.exp(-r2 / (2 * .35**2))
    w /= w.sum(1, keepdims=True)
    xc = x - (w[:, :, None] * x).sum(1)[:, None]
    covariance = xc.transpose(0, 2, 1) @ (xc * w[:, :, None]) + .01 * np.eye(3)
    inverse = np.linalg.inv(covariance)
    rows = []
    for curve in np.arange(0, 2.01, .25):
        pos = z - b[:, None] + curve * sign[:, None] * tangent_sq >= 0
        dual = pos.any(1) & (~pos).any(1)
        gradient = (inverse @ ((w * pos)[:, :, None] * xc).sum(1)[:, :, None]).squeeze(2)
        u = gradient / np.maximum(1e-5, np.linalg.norm(gradient, axis=1, keepdims=True))
        angle = np.rad2deg(np.arccos(np.clip((u * normal).sum(1), -1, 1)))
        delta = np.linalg.norm(normal - u, axis=1)
        t = (x * u[:, None]).sum(-1)
        row = dict(curve=curve, n=n, dual=int(dual.sum()))
        row["q25"], row["median"], row["q75"] = np.quantile(angle[dual], [.25, .5, .75])
        for label, projection, eps in [("exact", z, 0), ("fit", t, 0), ("widened", t, delta)]:
            lo = np.where(~pos, projection - r2, -np.inf).max(1) - eps
            hi = np.where(pos, projection + r2, np.inf).min(1) + eps
            covered = ((lo <= b) & (hi >= b))[dual]
            row[label] = covered.mean()
            if label != "fit" and curve <= 1:
                assert covered.all()
        gaussian = (vote * pos).sum(1) > (vote * ~pos).sum(1)
        pred = fieldnet(net, pos, offsets, radius)
        row["nearest"] = np.mean(pos[:, 0] != target)
        row["gaussian"] = np.mean(gaussian != target)
        row["frozen"] = np.mean(pred != target)
        row["wrong"] = np.count_nonzero(pred != target)
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "synthetic.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
