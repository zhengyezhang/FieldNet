import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ebsd.crystal import CACHE, cosines, data, degrees, rel
from ebsd.plane import sdf

WINDOWS = ("in718", "in718_1", "in718_2", "in718_3", "in718_4")
SPAN = slice(2, 79)
TRAINING = np.s_[:65, :48, :48]


def norm(a):
    x = np.ascontiguousarray(a, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@njit
def angles(a, b):
    out = np.empty(len(a))
    for i in range(len(a)):
        out[i] = degrees(cosines(rel(a[i], b[i]), False))
    return out


def score(truth, pred, hidden):
    if pred.shape != truth.shape:
        raise ValueError((pred.shape, truth.shape))
    np.testing.assert_allclose(np.linalg.norm(pred[hidden], axis=-1), 1, rtol=0, atol=5e-6)
    a = angles(norm(truth[hidden]).reshape(-1, 4), norm(pred[hidden]).reshape(-1, 4))
    return dict(n_scored=len(a), wrong=int((a > 10).sum()), angle_mean=a.mean(), error=np.mean(a > 10))


def prediction(folder, source, name):
    with np.load(folder / source / (name + ".npz")) as f:
        return f["q"]


def evaluate(folder, methods):
    rows = []
    for name in WINDOWS:
        d = data(name)
        q = d["quat"]
        if q.shape != (80, 96, 96, 4) or d["start"][0] < 65 or not np.all(d["phase"] == 1):
            raise ValueError(name)
        seen = np.zeros(80, dtype=bool)
        seen[2::4] = True
        for method in methods:
            if method == "sdf":
                ix = sdf(d, 4)
                assert seen[ix // (96 * 96)].all()
                pred = q.reshape(-1, 4)[ix].reshape(q.shape)[SPAN]
            else:
                pred = prediction(folder, method, name)
            metrics = score(q[SPAN], pred, ~seen[SPAN])
            rows.append(dict(name=name, method=method, **metrics))
    return pd.DataFrame(rows)


def training_block(path, folder):
    with np.load(path) as f:
        truth = f["q"][TRAINING]
        valid = f["valid"][TRAINING] & (f["phase"][TRAINING] == 1)
        grains = np.unique(f["feature_id"][TRAINING][valid])
    hidden = valid.copy()
    hidden[::4] = False
    pred = prediction(folder, "in718", "training")
    return dict(distinct_training_grains=len(grains), **score(truth, pred, hidden))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=CACHE / "qrbsa")
    parser.add_argument("--methods", nargs="+", choices=["sdf", "in100", "in718"], default=["sdf", "in100", "in718"])
    parser.add_argument("--training", type=Path)
    args = parser.parse_args()
    scores = evaluate(args.predictions, args.methods)
    print(scores.to_csv(index=False), end="")
    print(scores.groupby("method")[["error", "angle_mean"]].mean().to_csv(), end="")
    if args.training:
        print(training_block(args.training, args.predictions))
