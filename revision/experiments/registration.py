import numpy as np
import pandas as pd

from .crystal import SHIFTS, density, orientation, select, shifts


def shift_report(counts, name, output):
    minima = counts.min(axis=1)
    zero = counts[:, 4]
    rows = pd.DataFrame(counts, columns=[f"dy{y:+d}_dx{x:+d}" for y, x in SHIFTS])
    rows.insert(0, "lower_section", np.arange(len(rows)))
    rows["minimum"] = minima
    rows["zero_is_minimum"] = zero == minima
    rows["number_of_minima"] = (counts == minima[:, None]).sum(axis=1)
    rows.to_csv(output / f"{name}_shifts.csv", index=False)
    return dict(
        material=name,
        pairs=len(counts),
        zero_minimum=int((zero == minima).sum()),
        unique_zero=int(((zero == minima) & (rows.number_of_minima == 1)).sum()),
    )


def run(inputs, output):
    a = np.load(inputs / "in718.npz")
    eu, valid = a["euler"], a["valid"]
    weights = (1.0, 1.0, 1.0)
    counts = []
    planar = []
    depths = []
    for e, v in zip(eu, valid):
        grid = orientation(e, v)
        d = density(grid, weights)[:, 0]
        depths.append(d[0] - d[1:].mean())
        interior = select(grid, np.s_[:, 1:-1, 1:-1])
        planar.append(density(interior, weights)[1:, 0].mean())
        counts.append(shifts(grid))
    pooled = np.sum(counts, axis=0)
    result = shift_report(pooled, "in718", output)
    n, z, y, x = valid.shape
    length = n * (z - 1) * (y - 2) * (x - 2) / 1000
    offset = np.mean(planar)
    result.update(
        archived_full=np.mean(depths),
        archived_interior=pooled[:, 4].sum() / length - offset,
        minimum_interior=pooled.min(axis=1).sum() / length - offset,
    )
    pd.DataFrame([result]).to_csv(output / "in718_registration.csv", index=False)
    print(result, flush=True)
