from itertools import product

import numpy as np
import pandas as pd

from .crystal import axis_counts, lengths, orientation, select, shifts
from .registration import shift_report

GEOMETRY = {
    "IA": ((540, 261, 488), (0.7597, 1.0, 0.7597)),
    "NoIA": ((547, 261, 494), (0.75, 1.0, 0.75)),
}
TARGET = (409, 261, 369)
PLACEMENTS = ((0.0, 0.0), *product((-0.25, 0.25), repeat=2))


def indices(shape, step, target, position):
    dz, dx = position
    return tuple(
        np.clip(
            np.floor(((np.arange(k) - (k - 1) / 2) + delta) / s + n / 2).astype(int),
            0,
            n - 1,
        )
        for n, s, k, delta in zip(shape, step, target, (dz, 0.0, dx))
    )


def accumulate(euler, phases, step, target=None, position=(0.0, 0.0), chunk_size=6):
    native = target is None
    shape = tuple(euler.shape[:3])
    target = shape if native else target
    z = target[0]
    if native:
        iz, iy, ix = [np.arange(n) for n in shape]
    else:
        iz, iy, ix = indices(shape, step, target, position)
    total = np.zeros((3, 2), dtype="int64")
    shifted = []
    for start in range(0, z, chunk_size):
        stop = min(start + chunk_size, z)
        zi = iz[start : min(stop + 1, z)]
        sl = slice(zi[0], zi[-1] + 1)
        sub = np.ix_(zi - zi[0], iy, ix)
        e = euler[sl][sub]
        mask = np.asarray(phases[sl]).reshape(-1, shape[1], shape[2])[sub] > 0
        grid = orientation(e, mask)
        total[0] += axis_counts(grid, 0)
        if native:
            shifted.append(shifts(grid))
        core = select(grid, np.s_[: stop - start, :, :])
        for axis in (1, 2):
            total[axis] += axis_counts(core, axis)
    return total / lengths(target, step if native else (1.0, 1.0, 1.0))[
        :, None
    ], np.vstack(shifted) if native else None


def from_volume(path, name):
    import h5py

    shape, step = GEOMETRY[name]
    with h5py.File(path, "r") as f:
        g = f["DataContainers/ImageDataContainer"]
        e = g["CellData/EulerAngles"]
        p = g["CellData/Phases"]
        if tuple(e.shape) != shape + (3,):
            raise ValueError(f"Unexpected volume size for {name}")
        np.testing.assert_allclose(
            g["_SIMPL_GEOMETRY/SPACING"][:][::-1], step, atol=0.000051
        )
        native, counts = accumulate(e, p, step)
        iso = []
        for pos in PLACEMENTS:
            print("Common grid", name, pos, flush=True)
            iso.append(accumulate(e, p, step, TARGET, pos)[0])
    return {"native": native, "counts": counts, "iso": np.array(iso)}


def decompose(delta):
    z, y, x = delta
    plane = (x + y) / 2
    rows = {}
    for label, (total, cube) in zip(
        ("normal", "in_plane", "depth"), [z, plane, z - plane]
    ):
        rows[label] = {"total": total, "near_cube": cube, "other": total - cube}
    return rows


def run(inputs, output, raw=None):
    sheets = []
    report = []
    for name in GEOMETRY:
        if raw is not None:
            data = from_volume(raw / f"{name}.dream3d", name)
            np.savez_compressed(output / f"aa6014_{name}.npz", **data)
        else:
            with np.load(inputs / f"aa6014_{name}.npz") as f:
                data = dict(f)
        sheets.append(data)
        report.append(shift_report(data["counts"], name, output))
    ia, noia = sheets
    pd.DataFrame(report).to_csv(output / "aa6014_registration.csv", index=False)
    table = []
    for grid, delta in [
        ("native", noia["native"] - ia["native"]),
        ("common_1um", noia["iso"][0] - ia["iso"][0]),
    ]:
        d = decompose(delta)
        for label in ("near_cube", "other", "total"):
            table.append(
                dict(
                    grid=grid,
                    population=label,
                    **{key: row[label] for key, row in d.items()},
                )
            )
    pairs = []
    for i, j in product(range(5), repeat=2):
        d = decompose(noia["iso"][j] - ia["iso"][i])
        row = dict(
            ia_z=PLACEMENTS[i][0],
            ia_x=PLACEMENTS[i][1],
            noia_z=PLACEMENTS[j][0],
            noia_x=PLACEMENTS[j][1],
        )
        for key in ("normal", "depth"):
            row[key + "_increment"] = d[key]["total"]
            row[key + "_share_pct"] = 100 * d[key]["near_cube"] / d[key]["total"]
        row["ranking_preserved"] = (
            d["normal"]["near_cube"] > d["normal"]["other"]
            and d["depth"]["other"] > d["depth"]["near_cube"]
        )
        pairs.append(row)
    pd.DataFrame(table).to_csv(output / "aa6014_table2.csv", index=False)
    pd.DataFrame(pairs).to_csv(output / "aa6014_placements.csv", index=False)
    print(pd.DataFrame(table).to_string(index=False), flush=True)
    print(report, flush=True)
