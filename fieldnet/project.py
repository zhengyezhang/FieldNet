import argparse
import numpy as np
from numba import njit
from data import HERE, TEST, OFFSETS, DEVS, load, SHEETS
from probe_stats import estimates
from crystal import marks, rel, degrees, cosines, twin


@njit(cache=True)
def flag(q, p, h, i, j):
    if min(p[i], p[j]) == 0 or i == j:
        return 0
    if p[i] != p[j]:
        return 2
    t = rel(q[i], q[j])
    theta = degrees(cosines(t, p[i] == h))
    if theta < 15:
        return 0
    return 5 if theta >= 51 and p[i] != h and degrees(twin(t)) <= 5 else 1


@njit(cache=True)
def phi(r, w, b):

    e = 0.0
    for i in range(3):
        v = 0.0
        for a in range(3):
            v += r[3 * i + a] / 3
        for a in range(3):
            u = r[3 * i + a]
            e += w[i, 0] * np.hypot(u, b[i]) + w[i, 1] * np.hypot(u - v, b[i])
    return e + w[3, 0] * np.hypot(r[9], b[3])


@njit(cache=True)
def solve(q, p, h, shape, ids, sites, refs, z, r, w, b):
    steps = (shape[1] * shape[2], shape[2], 1)
    changes = np.zeros(8, np.int64)
    initial = phi(r, w, b)
    spent = 0.0
    for sweep in range(8):
        for i, site in enumerate(sites):
            current = ids[site]
            k0 = 0
            while refs[i, k0] != current:
                k0 += 1
            base = phi(r, w, b)
            for k in range(4):
                candidate = refs[i, k]
                if candidate < 0 or candidate == current or min(p[candidate], p[current]) == 0:
                    continue
                cost = z[i, k0] - z[i, k]
                new = r.copy()
                for a in range(3):
                    step = steps[a]
                    for sign in (-1, 1):
                        c = (site // step) % shape[a] + sign
                        if c < 0 or c >= shape[a]:
                            continue
                        adj = ids[site + sign * step]
                        old = flag(q, p, h, current, adj)
                        other = flag(q, p, h, candidate, adj)
                        for t in range(3):
                            new[t * 3 + a] += ((other >> t) & 1) - ((old >> t) & 1)
                new[9] += int(p[candidate] == 2) - int(p[current] == 2)
                after = phi(new, w, b)
                if after + cost < base - 1e-7:
                    spent += cost
                    r[:] = new
                    changes[sweep] += 1
                    current = candidate
                    k0 = k
                    ids[site] = current
                    base = after
        if changes[sweep] == 0:
            break
    return changes, initial, phi(r, w, b) + spent


def counts(q, p, h, shape, ids):
    marks_pred = marks(q, p, h, shape, ids)
    return np.r_[
        np.concatenate([((marks_pred & v) > 0).sum(0) for v in (1, 2, 4)]), (p[ids] == 2).sum()
    ].astype(float)


def project(name, source, dest, rep=0, strength=1.0, pair=False):
    d, m = load(name, "val" if name in DEVS else "test", rep)
    info = estimates(name, rep, pairs=pair)
    h = int(d["hex"])
    p = np.where(m, d["phase"], 0).astype("i1").ravel()
    q = np.where(m[..., None], d["quat"], 0.0).reshape(-1, 4).astype(float)
    q[p > 0] /= np.linalg.norm(q[p > 0], axis=1, keepdims=True)
    ids = np.load(source / (name + ".npy"))
    assert m.ravel()[ids].all()
    with np.load(source / (name + ".npz")) as file:
        rows, refs, z = file["rows"], file["refs"], file["z"][:, 0]
    assert m.ravel()[refs[refs >= 0]].all() and (~m.ravel()[rows]).all()

    rank = np.sort(z, axis=1)
    margin = rank[:, -1] - rank[:, -2]
    idx = np.flatnonzero(margin < 1.5)
    idx = idx[np.argsort(margin[idx], kind="stable")]
    length = info["length_mm"]
    target = np.concatenate([info[("pair_" if pair else "") + k] * length for k in "HIS"])
    target = np.r_[target, (p == 2).sum() * 8.0]
    r = counts(q, p, h, m.shape, ids) - target
    weights = strength * np.array([[0.025, 0.18], [0.24, 0.08], [0.025, 0.15], [0.45, 0.0]])
    widths = np.r_[
        [np.sqrt((info["var_" + k] * length**2).mean()) * 0.25 + 1.0 for k in "HIS"],
        np.sqrt(1 + 8 * target[-1]) * 0.25,
    ]
    moves, before, after = solve(
        q, p, h, m.shape, ids, rows[idx], refs[idx], z[idx], r, weights, widths
    )
    np.testing.assert_allclose(counts(q, p, h, m.shape, ids) - target, r, atol=1e-6)
    assert after <= before + 1e-5 and (ids[m.ravel()] == np.flatnonzero(m)).all()
    dest.mkdir(exist_ok=True)
    np.save(dest / (name + ".npy"), ids)
    print(name, len(idx), moves.tolist(), round(before, 3), round(after, 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--pair", action="store_true")
    args = ap.parse_args()
    for name in TEST + OFFSETS + DEVS + SHEETS:
        if (HERE / args.source / (name + ".npz")).exists():
            project(name, HERE / args.source, HERE / args.out, args.rep, args.strength, args.pair)
