import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

if __package__:
    from .crystal import scale
    from .design import origins, strata
else:
    from crystal import scale
    from design import origins, strata


def observables(E, D, extra=False):
    s = scale(D)
    for k, b in [("H", 1), ("I", 2), ("S", 4), ("G", 1), ("B", 3)] + (
        [("H10", 8), ("H20", 16), ("S3", 32), ("S9", 64)] if extra else []
    ):
        y = ((E & b) > 0) * s
        if k == "G":
            y -= ((E & 4) > 0) * s
        yield k, y


def directions(y):
    return np.column_stack((y, y.mean(1), y[:, 0] - y[:, 1:].mean(1), y[:, 2] - y[:, 1]))


@njit(cache=True)
def moments(y, x, block):
    n, L = block.shape
    vy = v = c = vu = k = mu = 0.0
    for row in block:
        m = 0.0
        for i in row:
            m += x[i] / L
        sy = sy2 = su = su2 = 0.0
        for i in row:
            x[i] -= m
            b, a = x[i], y[i]
            v += b * b
            sy += a
            sy2 += a * a
            su += b * a
            su2 += b * b * a * a
            k += b * b * a
        c += su
        mu += sy
        vy += sy2 - sy * sy / L
        vu += su2 - su * su / L
    v /= n * L
    mu /= n * L
    vy = max(vy, 0) / (L * n * n)
    c /= L * n * n
    if v < 1e-25:
        return mu, vy * 0.5, vy * 0.5, 0.0, 0.0, 0.0
    w = v / n
    vu = max(0.0, vu) / (L * n * n * v * v)
    k /= L * n * n * v
    penalty = (w * vu + k * k) * 0.5
    return mu, vy * 0.5, 0.5 * max(0.0, vy - c * c / w) + penalty, v, c / w, penalty


@njit(cache=True)
def sampled(y, x, ix, v):
    reps, folds, n = ix.shape
    output = np.zeros((reps, 3))
    for r in range(reps):
        Y = X1 = X2 = U1 = U2 = VY = VU = K1 = K2 = 0.0
        for a, b in zip(ix[r, 0], ix[r, 1]):
            f, g = y[a], y[b]
            p, q = x[a], x[b]
            Y += f + g
            VY += (f - g) ** 2
            if v:
                u = p * f / v
                t = q * g / v
                X1 += p
                X2 += q
                U1 += u
                U2 += t
                VU += (u - t) ** 2
                K1 += p * u
                K2 += q * t
        output[r, 0] = Y / (2 * n)
        output[r, 1] = output[r, 0] - (U1 * X2 + U2 * X1) / (2 * n**2)
        output[r, 2] = (VY / 2 + v / n * (VU / 2 - U1 * U2) + K1 * K2 / n**2) / (2 * n**2)
    return output


def plane_var(y, shape, den):
    z = y.reshape(*shape, 3).mean(axis=(1, 2))
    z[:, 1:] = (z[:, 1:] + np.roll(z[:, 1:], -1, axis=0)) / 2
    d = directions(z)
    return sum(t.var(0) * (len(t) / len(d)) ** 2 for t in np.array_split(d, len(d) // (2 * den)))


def indices(block, R, offset):
    a = np.empty((R, 2, len(block)), np.int32)
    for r in range(R):
        rg = np.random.default_rng(r + offset)
        for j in range(2):
            a[r, j] = origins(block, rg, 1).ravel()
    return a


def run(D, E, F, name, den, R, offset, aux="FieldNet", width=1, extra=False):
    shape = D["phase"].shape
    b = strata(shape, den)
    ix = indices(b, R, offset)
    rows = []
    raw = {}
    for (label, y), (_, x) in zip(observables(E, D, extra), observables(F, D, extra)):
        if label in ["S", "S3", "S9", "G"] and not name.startswith(("in718", "in100")):
            continue
        if label in ["I", "B"] and not name.startswith(("ti64", "zrnb", "e309l", "amt", "amti")):
            continue
        pv = plane_var(y, shape, den)
        if width:
            x = gaussian_filter(
                x.reshape(*shape, 3), (width, width, width, 0), mode="reflect"
            ).reshape(-1, 3)
        for j, (tag, f, g) in enumerate(
            zip(["z", "y", "x", "m", "d", "a"], directions(y).T, directions(x).T)
        ):
            f = np.ascontiguousarray(f)
            g = np.ascontiguousarray(g)
            mu, dv, cv, v, alpha, pen = moments(f, g, b)
            row = dict(
                name=name,
                den=den,
                aux=aux,
                width=width,
                mark=label,
                axis=tag,
                ref=mu,
                sd_direct=dv**0.5,
                sd_cf=cv**0.5,
                sd_four=(dv / 2) ** 0.5,
                sd_plane=pv[j] ** 0.5,
                slope=alpha,
                penalty=pen,
            )
            if R:
                t = sampled(f, g, ix, v)
                direct, pred, var = t.T
                row.update(
                    draw0=pred[0],
                    se0=np.sqrt(max(0, var[0])),
                    bias=(pred - mu).mean(),
                    rmse=np.sqrt(np.mean((pred - mu) ** 2)),
                    coverage=(abs(pred - mu) <= 1.96 * np.maximum(var, 0) ** 0.5).mean(),
                    avar=var.mean(),
                    negative=(var < 0).mean(),
                    sign=(pred * mu > 0).mean(),
                )
                raw[label + tag] = t
            rows.append(row)
    return rows, raw
