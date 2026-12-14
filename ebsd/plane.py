import numpy as np
from numba import njit

if __package__:
    from .crystal import arrays, cosines, rel
else:
    from crystal import arrays, cosines, rel


@njit(cache=True)
def eq(q, p, h, a, b):
    return p[a] == p[b] and (p[a] == 0 or cosines(rel(q[a], q[b]), p[a] == h) >= 0.9961946980917455)


@njit(cache=True)
def signed(q, p, h, center, source, ny, nx, dis, offset):
    inside = eq(q, p, h, center, source)
    value = dis[-1]
    for j, (dy, dx) in enumerate(offset):
        if 0 <= center % nx + dx < nx and 0 <= center // nx % ny + dy < ny:
            if eq(q, p, h, center + dy * nx + dx, source) != inside:
                value = dis[j]
                break
    return (value - 0.5) * (1 if inside else -1)


@njit(cache=True)
def interp(q, p, h, shape, den, dis, offset):
    nz, ny, nx = shape
    step = nx * ny
    out = np.arange(p.size, dtype=np.int32)
    for i in range(step):
        for z in range(den // 2, nz - den, den):
            a = i + z * step
            b = a + den * step
            da = db = 1.0
            if not eq(q, p, h, a, b):
                da = signed(q, p, h, a, a, ny, nx, dis, offset) - signed(
                    q, p, h, a, b, ny, nx, dis, offset
                )
                db = signed(q, p, h, b, b, ny, nx, dis, offset) - signed(
                    q, p, h, b, a, ny, nx, dis, offset
                )
            for j in range(1, den):
                out[a + j * step] = a if (den - j) * da > j * db else b
        for z in range(den // 2):
            out[z * step + i] = den // 2 * step + i
        for z in range(nz - den // 2 + 1, nz):
            out[z * step + i] = (nz - den // 2) * step + i
    return out


def sdf(D, den):
    xy = np.array([(a, b) for a in range(-16, 17) for b in range(-16, 17)])
    r = np.linalg.norm(xy * D["spacing"][1:] / min(D["spacing"][1:]), axis=1)
    i = np.argsort(r)
    i = i[(r[i] > 0) & (r[i] <= 16)]
    return interp(*arrays(D), D["phase"].shape, den, r[i], xy[i])
