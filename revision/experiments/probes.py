import numpy as np
import pandas as pd
from scipy import ndimage as nd

SHAPE = (80, 96, 96)
ORIGINS = ((20, 140, 111), (20, 44, 15), (20, 44, 207), (20, 236, 15), (20, 236, 207))
SPACING = (1.0, 0.6, 0.6)
STRIDE = (2, 2, 4)
BLOCK = (4, 4, 8)


def windows(phase):
    for origin in ORIGINS:
        yield phase[tuple(slice(k, k + n) for k, n in zip(origin, SHAPE))]


def morphology(phase, points):
    rows = []
    for i, grid in enumerate(windows(phase)):
        name = "ti64" if i == 0 else f"ti64_{i}"
        labels, count = nd.label(grid == 2)
        boundary = np.unique(
            np.concatenate([np.take(labels, [0, -1], axis=a).ravel() for a in range(3)])
        )
        interior = np.setdiff1d(np.arange(1, count + 1), boundary)
        records = points[
            (points.window == name) & (points.method == "mixedfield")
        ].sort_values("reference_id")
        np.testing.assert_array_equal(interior, records.reference_id)
        np.testing.assert_array_equal(
            np.bincount(labels.ravel())[interior], records.reference_voxels
        )
        actual = nd.center_of_mass(grid == 2, labels, interior)
        np.testing.assert_allclose(
            actual, records[[f"centroid_local_{a}_vox" for a in "zyx"]], atol=1.0e-6
        )
        rows.append(
            dict(
                window=name,
                components=count,
                complete=len(interior),
                recovered=int((records.best_iou > 0.5).sum()),
                phase_fraction=np.mean(grid == 2),
            )
        )
    return pd.DataFrame(rows)


def mark(grid):
    axis_marks = []
    for d, step in enumerate(SPACING):
        length = grid.shape[d]
        values = np.zeros(grid.shape)
        values.swapaxes(0, d)[:-1] = (
            (np.diff(grid, axis=d) != 0).swapaxes(0, d)
            * 1000.0
            * length
            / (length - 1)
            / step
        )
        axis_marks.append(values)
    return sum(axis_marks) / 3


def nearest(grid):
    ix = [
        np.minimum((np.arange(size) + (step - 1) // 2) // step, size // step - 1) * step
        for size, step in zip(grid.shape, STRIDE)
    ]
    return grid[np.ix_(*ix)]


def blocks(values):
    a, b, c = BLOCK
    z, y, x = values.shape
    return (
        values.reshape(z // a, a, y // b, b, x // c, c)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(-1, a * b * c)
    )


def one_window(grid, rng, out, weight):
    y = blocks(mark(grid))
    x = blocks(nd.gaussian_filter(mark(nearest(grid)), sigma=1.0, mode="reflect"))
    x -= x.mean(1, keepdims=True)
    n, slots = x.shape
    v = np.mean(x * x)
    u = x * y / v if v > 0 else np.zeros_like(y)
    w = v / n
    beta = u.mean()

    def design(a):
        return a.var(axis=1).mean() / n

    direct = design(y) / 2
    assisted = direct + (-(beta**2) * w + w * design(u) + ((x * u).mean() / n) ** 2) / 2
    index = np.arange(n)
    for lo in range(0, len(out), 64):
        batch = out[lo : lo + 64]
        take = rng.integers(slots, size=(2, len(batch), n), dtype=np.int32)
        obs, pred, prod = [a[index, take] for a in (y, x, u)]
        t1, t2 = obs.mean(axis=-1)
        x1, x2 = pred.mean(axis=-1)
        u1, u2 = prod.mean(axis=-1)
        k1, k2 = (pred * prod).mean(axis=-1) / n

        def paired(a):
            return np.square(a[0] - a[1]).mean(axis=-1) / (2 * n)

        vy = paired(obs)
        variance = 0.5 * (vy - w * u1 * u2 + w * paired(prod) + k1 * k2)
        batch += np.array(
            [
                (t1 + t2) * weight / 2,
                (t1 + t2 - x1 * u2 - x2 * u1) * weight / 2,
                vy * weight**2 / 2,
                variance * weight**2,
            ]
        ).T
    return np.array([y.mean() * weight, direct * weight**2, assisted * weight**2])


def simulate(phase, repetitions, seed):
    rng = np.random.default_rng(seed)
    draws = np.zeros((repetitions, 4))
    design = sum(
        one_window(grid, rng, draws, 1 / len(ORIGINS)) for grid in windows(phase)
    )
    rows = []
    for col, method in enumerate(["direct", "nearest_assisted"]):
        error = draws[:, col] - design[0]
        variance = draws[:, col + 2]
        rows.append(
            dict(
                method=method,
                repetitions=repetitions,
                seed=seed,
                truth=design[0],
                mean_error=error.mean(),
                rmse=np.sqrt(np.mean(error**2)),
                empirical_sd=error.std(ddof=1),
                theoretical_sd=np.sqrt(design[col + 1]),
                rms_se=np.sqrt(variance.mean()),
                coverage_95=np.mean(
                    abs(error) <= 1.96 * np.sqrt(np.maximum(variance, 0))
                ),
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(
        draws,
        columns=["direct", "nearest_assisted", "variance_direct", "variance_assisted"],
    )


def run(inputs, output, repetitions, seed):
    phase = np.load(inputs / "ti64.npz")["phase"]
    example_regions(phase, inputs, output)
    points = pd.read_csv(inputs / "fig04_points.csv")
    regions = morphology(phase, points)
    regions.to_csv(output / "ti_regions.csv", index=False)
    stats, draws = simulate(phase, repetitions, seed)
    stats.to_csv(output / "ti_probes.csv", index=False)
    draws.to_csv(output / "ti_draws.csv", index=False)
    print(stats.to_string(index=False), flush=True)


def example_regions(phase, inputs, output):
    from scipy.spatial import cKDTree

    a = pd.read_csv(inputs / "fig04_shown.csv")
    full = pd.read_csv(inputs / "fig04_points.csv")
    a = a.merge(
        full[["window", "reference_id", "method", "intersect_voxels"]],
        on=["window", "reference_id", "method"],
        validate="one_to_one",
    )
    a["iou_recomputed"] = a.intersect_voxels / (
        a.reference_voxels + a.prediction_voxels - a.intersect_voxels
    )
    np.testing.assert_allclose(a.iou_recomputed, a.best_iou, atol=1e-8)
    a.to_csv(output / "figure4_examples.csv", index=False)
    grid = list(windows(phase))[4]
    labels, _ = nd.label(grid == 2)
    first, second = [np.argwhere(labels == k) for k in [15, 28]]
    distance, closest = cKDTree(first).query(second)
    rows = []
    for k in np.flatnonzero(np.isclose(distance, distance.min())):
        start = first[closest[k]]
        end = second[k]
        if start[1] != 14 or end[1] != 14:
            continue
        for axis in np.flatnonzero(start != end):
            middle = start.copy()
            middle[axis] = end[axis]
            rows.append(
                dict(
                    window="ti64_4",
                    first_id=15,
                    second_id=28,
                    distance_voxels=distance[k],
                    first_zyx=" ".join(map(str, start)),
                    second_zyx=" ".join(map(str, end)),
                    bridge_zyx=" ".join(map(str, middle)),
                    phase_at_bridge=grid[tuple(middle)],
                )
            )
    if not rows:
        raise RuntimeError("Missing edge contact in window 4")
    pd.DataFrame(rows).to_csv(output / "figure9_edge_contact.csv", index=False)
