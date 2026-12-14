import numpy as np
import pandas as pd
import pymupdf as pdf

SCALES = [
    ("H_D", [-3, -1.5, 0, 1.5], [-10, 0, 10]),
    ("S_D", [-1.6, -0.8, 0, 0.8], [-5, 0, 5, 10]),
    ("I_M", [-3, -1.5, 0], [10, 15, 20, 25, 30]),
    ("I_A", [-1.5, 0, 1.5], [0, 5, 10, 15, 20]),
]
METHODS = ["fieldnet", "pair_constrained", "direct", "fieldnet_assisted"]


def in_row(paths, i):
    top = 58 + i * 95
    return [p for p in paths if top - 0.1 < p["rect"].y0 < top + 61.1]


def calibrate(paths, left, units):
    ticks = sorted(
        [
            r["rect"].y0
            for r in paths
            if abs(r["rect"].x0 - left) < 0.01
            and abs(r["rect"].x1 - left - 2.0) < 0.01
            and r["rect"].height < 0.01
        ],
        reverse=True,
    )
    if len(ticks) != len(units):
        raise ValueError(f"Unexpected tick count at {left}: {ticks}")
    slope, offset = np.polyfit(ticks, units, 1)
    return lambda rect: slope * (rect.y0 + rect.y1) / 2 + offset


def extract(filename, contrasts):
    with pdf.open(filename) as doc:
        paths = doc[0].get_drawings()
    entries = []
    for index, (metric, units, panel_b_units) in enumerate(SCALES):
        row = in_row(paths, index)
        measure = calibrate(row, 341, units)
        reference = calibrate(row, 143, panel_b_units)
        pooled = [
            reference(q["rect"])
            for q in row
            if 270 < q["rect"].x0 < 297 and len(q["items"]) > 2
        ]
        for j, (x, segments) in enumerate(
            zip([363.14, 404.243, 445.346, 486.449], [3, 12, 8, 8])
        ):
            vals = np.array(
                [
                    measure(q["rect"])
                    for q in row
                    if len(q["items"]) == segments
                    and abs((q["rect"].x0 + q["rect"].x1) / 2 - x) < 19
                ]
            )
            if len(vals) != (3 if j < 2 else 32):
                raise ValueError(f"Unexpected symbol count: {metric} {METHODS[j]}")
            if j in (0, 1, 3):
                np.testing.assert_allclose(
                    vals[0], pooled[{0: 2, 1: 3, 3: 4}[j]] - pooled[0], atol=0.0001
                )
            if j == 0 and metric in ("H_D", "I_A"):
                original = (
                    contrasts[contrasts.metric == metric].groupby("rep").error.mean()
                )
                np.testing.assert_allclose(vals, original, atol=0.00025)
            for k, val in enumerate(vals, 1):
                entries.append([metric, METHODS[j], k, val, pooled[0]])
    return pd.DataFrame(
        entries, columns=["metric", "method", "draw", "error", "dense_from_panel_b"]
    )


def summarize(data):
    rows = []
    for (metric, method), g in data.groupby(["metric", "method"], sort=False):
        subsets = (
            [("masks_2_3", g[g.draw > 1]), ("masks_1_3", g)]
            if method in METHODS[:2]
            else [("probes_1_32", g)]
        )
        for sample, v in subsets:
            e = v.error.to_numpy()
            mse = np.mean(e * e)
            rows.append(
                dict(
                    metric=metric,
                    method=method,
                    sample=sample,
                    n=len(e),
                    rmse=np.sqrt(mse),
                    mean_error=e.mean(),
                    sample_sd=e.std(ddof=1),
                    squared_mean_share_pct=100 * e.mean() ** 2 / mse,
                )
            )
    stats = pd.DataFrame(rows)
    maps = (
        stats[stats.method.isin(METHODS[:2])]
        .pivot(index=["metric", "sample"], columns="method", values="rmse")
        .reset_index()
    )
    maps["reduction_pct"] = 100 * (1 - maps.pair_constrained / maps.fieldnet)
    return stats, maps


def run(inputs, output):
    data = extract(inputs / "fig05.pdf", pd.read_csv(inputs / "fig09_contrasts.csv"))
    stats, maps = summarize(data)
    data.to_csv(output / "figure5_errors.csv", index=False)
    stats.to_csv(output / "error_statistics.csv", index=False)
    maps.to_csv(output / "mask_reductions.csv", index=False)
    print(maps.to_string(index=False), flush=True)
