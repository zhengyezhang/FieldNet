import numpy as np
import pandas as pd

if __package__:
    from .crystal import RESULTS
    from .estimate import directions
else:
    from crystal import RESULTS
    from estimate import directions

SHEETS = ("IA", "NoIA")
BUDGETS = (14400, 28800, 57600, 115200)
REPEATS = 4096


def census(name, region="full"):
    frame = pd.read_csv(RESULTS / f"{name}_census.csv")
    if region == "five":
        frame = frame[frame.region.str.startswith("w")].groupby("axis").mean(numeric_only=True)
    else:
        frame = frame[frame.region == region].set_index("axis")
    return frame.loc[list("zyx")]


def matrix(name):
    with np.load(RESULTS / f"{name}_hist.npz") as archive:
        h = archive["full"]
    i = np.flatnonzero(h)
    v = census(name)
    scale = (v["size"] / (v["size"] - 1) / v.pitch_um).to_numpy()
    codes = i[:, None] >> np.array([0, 4, 8])
    m = np.column_stack([directions(((codes & b) > 0) * scale) for b in (1, 2, 4, 8)])
    other = m[:, 6:12] - m[:, 18:24]
    margin = 2 * m[:, 18:24] - m[:, 6:12]
    return h[i] / h.sum(), np.column_stack([m, other, margin])


def detection(n, label, sign, estimate, se):
    point = int(np.count_nonzero(sign * estimate > 0))
    resolved = int(np.count_nonzero(sign * estimate > 1.96 * se))
    reps = len(estimate)
    return dict(
        origins=n,
        quantity=label,
        sign=sign,
        replays=reps,
        point_n=point,
        interval_n=resolved,
        point_pct=100 * point / reps,
        interval_pct=100 * resolved / reps,
    )


def simulate():
    rng = np.random.default_rng(2007)
    labels = [k + a for k in ("H10", "H15", "H20", "C", "Other", "Margin") for a in "zyxmda"]
    populations = [matrix(k) for k in SHEETS]
    archive = {"labels": labels}
    rows = []
    decisions = []
    for n in BUDGETS:
        truth = []
        variance = []
        estimates = []
        sample_variance = []
        for p, m in populations:
            truth.append(p @ m)
            variance.append((p @ (m * m) - (p @ m) ** 2) / n)
            h = rng.multinomial(n, p, size=REPEATS) / n
            estimates.append(h @ m)
            sample_variance.append((h @ (m * m) - (h @ m) ** 2) / (n - 1))
        t = truth[1] - truth[0]
        sd = np.sqrt(variance[0] + variance[1])
        x = estimates[1] - estimates[0]
        se = np.sqrt(sample_variance[0] + sample_variance[1])
        archive[f"est_{n}"] = x
        archive[f"se_{n}"] = se
        for i, label in enumerate(labels):
            pred = x[:, i]
            s = se[:, i]
            rows.append(
                dict(
                    n=n,
                    label=label,
                    truth=t[i],
                    sd=sd[i],
                    rmse=np.mean((pred - t[i]) ** 2) ** 0.5,
                    cover=(abs(pred - t[i]) <= 1.96 * s).mean(),
                    positive=(pred > 0).mean(),
                    pos_ci=(pred > 1.96 * s).mean(),
                    draw0=pred[0],
                    se0=s[0],
                )
            )
        for label, sign in [("H15z", 1), ("Otherz", 1), ("Marginz", 1), ("Margind", -1)]:
            i = labels.index(label)
            decisions.append(detection(n, label, sign, x[:, i], se[:, i]))
    pd.DataFrame(rows).to_csv(RESULTS / "sheet.csv", index=False)
    np.savez_compressed(RESULTS / "aa6014_linear_4096.npz", **archive)
    return decisions


def texture():
    rng = np.random.default_rng(440)
    rows = []
    decisions = []
    archive = {
        "labels": [
            "f_IA",
            "f_NoIA",
            "Q_IA",
            "Q_NoIA",
            "abundance_term",
            "intensity_term",
            "delta_Q",
            "se_delta_Q",
        ]
    }
    for n in BUDGETS + (460800, 1843200, 7372800):
        fractions = []
        rates = []
        rv = []
        for key in SHEETS:
            with np.load(RESULTS / f"{key}_hist.npz") as hist:
                h = hist["full_cube"]
            u = np.flatnonzero(h)
            s = census(key).iloc[0]
            m = np.column_stack(
                (u >= 4096, ((u & 8) > 0) * s["size"] / (s["size"] - 1) / s.pitch_um)
            )
            p = h[u] / h.sum()
            draw = np.vstack([p, rng.multinomial(n, p, size=REPEATS) / n])
            a, b = (draw @ m).T
            frac = b / a
            vr = ((draw @ m[:, 1] ** 2) - 2 * frac * (draw @ (m[:, 0] * m[:, 1])) + frac**2 * a) / (
                (n - 1) * a * a
            )
            rates.append(frac)
            fractions.append(a)
            rv.append(vr)
        A, B = fractions
        X, Y = rates
        g = 0.5 * (A + B) * (Y - X)
        f = 0.5 * (B - A) * (X + Y)
        c = Y - X
        se = np.sqrt(sum(rv))
        e = 1.96 * se
        rows.append(
            dict(
                n=n,
                composition=f[0],
                intensity=g[0],
                diff=c[0],
                f_rmse=np.mean((f[1:] - f[0]) ** 2) ** 0.5,
                g_rmse=np.mean((g[1:] - g[0]) ** 2) ** 0.5,
                negative=(c[1:] < 0).mean(),
                negative_ci=(c[1:] + e[1:] < 0).mean(),
                cover=(abs(c[1:] - c[0]) <= e[1:]).mean(),
                se=se[0],
            )
        )
        archive[f"surveys_{n}"] = np.column_stack([A, B, X, Y, f, g, c, se])[1:]
        decisions.append(detection(n, "delta_Q", -1, c[1:], se[1:]))
    pd.DataFrame(rows).to_csv(RESULTS / "decomposition.csv", index=False)
    np.savez_compressed(RESULTS / "aa6014_nonlinear_4096.npz", **archive)
    return decisions


def contributions():
    changes = []
    terms = []
    for region in ("full", "inner", "five"):
        left, right = [census(k, region) for k in SHEETS]
        all_h = (right.H15 - left.H15).to_numpy() * 1000
        contact = (right.H15cube - left.H15cube).to_numpy() * 1000
        values = np.column_stack([all_h, contact, all_h - contact])
        mean = values[1:].mean(axis=0)
        for label, row in zip(
            ("z", "y", "x", "in_plane", "depth_contrast"), [*values, mean, values[0] - mean]
        ):
            changes.append(
                dict(
                    region=region,
                    traverse=label,
                    delta_H=row[0],
                    delta_touching=row[1],
                    delta_other=row[2],
                )
            )
        a, b = left.iloc[0], right.iloc[0]
        u, v = a.H15cube / a.cube_fraction, b.H15cube / b.cube_fraction
        terms.append(
            dict(
                volume=region,
                delta_Cz=contact[0],
                fraction_term=500 * (u + v) * (b.cube_fraction - a.cube_fraction),
                intensity_term=500 * (a.cube_fraction + b.cube_fraction) * (v - u),
            )
        )
    pd.DataFrame(changes).to_csv(RESULTS / "fig11_changes_mm-1.csv", index=False)
    pd.DataFrame(terms).to_csv(RESULTS / "fig11_normal_terms_mm-1.csv", index=False)
    q = pd.read_csv(RESULTS / "cube_sensitivity.csv")
    a, b = [q[q.name == k].set_index(["cube_deg", "H_deg"]) for k in SHEETS]
    sensitivity = pd.DataFrame(
        {
            "z_share_pct": 100 * (b.Htouch - a.Htouch) / (b.H - a.H),
            "intensity_ratio": b.intensity / a.intensity,
        }
    )
    sensitivity.reset_index().sort_values(["H_deg", "cube_deg"]).to_csv(
        RESULTS / "fig12_tolerance.csv", index=False
    )


if __name__ == "__main__":
    contributions()
    decisions = simulate() + texture()
    pd.DataFrame(decisions).to_csv(RESULTS / "fig12_survey_counts.csv", index=False)
