import sys
import numpy as np
import pandas as pd
from numba import njit
from data import HERE, SHEETS

sys.path.insert(0, str(HERE / "eval"))
from source_data import read_window
from score import evaluate
from crystal import edge, cosines, arrays, scale


@njit(cache=True)
def cube(q):
    return np.array([cosines(t, False) >= np.cos(np.pi / 36) for t in q])


def counts(d, ids, c):
    h = (edge(d, ids) & 1) > 0
    zyx = h.mean(0) * scale(d) * 1000
    hit = c[ids]
    count = np.array(
        [(h[:, j] & (hit | np.roll(hit, -step))).mean() for j, step in enumerate([96 * 96, 96, 1])]
    )
    other = count * scale(d) * 1000
    return dict(
        H_z=zyx[0],
        H_D=zyx[0] - zyx[1:].mean(),
        cube_z=other[0],
        cube_D=other[0] - other[1:].mean(),
        cube_fraction=hit.mean(),
    )


def check():
    out = []
    for name in SHEETS:
        d, m = read_window(name, 0)
        c = cube(arrays(d)[0])
        ref = counts(d, np.arange(m.size, dtype="i"), c)
        for model, ids in [
            ("FieldNet", np.load(HERE / "sheets" / (name + ".npy"))),
            ("FieldNet constrained", np.load(HERE / "sheets_pair" / (name + ".npy"))),
        ]:
            score, _ = evaluate(name, ids, d, m)
            row = dict(
                name=name,
                model=model,
                **{k: score[k] for k in ["mask_sha256", "err", "zone", "Bf1", "tolerant_f1"]},
            )
            for k, t in counts(d, ids, c).items():
                row[k] = t
                row["ref_" + k] = ref[k]
                row["abs_" + k] = abs(t - ref[k])
            out.append(row)
        print(name, flush=True)
    out = pd.DataFrame(out)
    out.to_csv(HERE / "sheets.csv", index=False)
    print(
        out.groupby("model")[
            ["err", "zone", "Bf1", "tolerant_f1", "abs_H_z", "abs_H_D", "abs_cube_z", "abs_cube_D"]
        ]
        .mean()
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    check()
