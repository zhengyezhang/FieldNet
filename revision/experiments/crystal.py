from itertools import product

import numpy as np

SHIFTS = tuple(product((-1, 0, 1), repeat=2))
COS_CUBE = np.cos(np.deg2rad(5))
COS_HAGB = np.cos(np.deg2rad(7.5))


def cubic_max(w, x, y, z):
    a, b, c, d = map(np.abs, (w, x, y, z))
    ab, cd = np.maximum(a, b), np.maximum(c, d)
    face = np.maximum(np.maximum(a + b, c + d), ab + cd) * np.sqrt(0.5)
    return np.maximum(np.maximum(ab, cd), np.maximum(0.5 * (a + b + c + d), face))


def orientation(euler, valid):
    a, b, c = np.moveaxis(euler.astype("float64"), -1, 0)
    tilt = np.sin(b / 2)
    flat = np.cos(b / 2)
    w = flat * np.cos((a + c) / 2)
    x = tilt * np.cos((a - c) / 2)
    y = tilt * np.sin((a - c) / 2)
    z = flat * np.sin((a + c) / 2)
    cube = (cubic_max(w, x, y, z) >= COS_CUBE) & valid
    return (np.stack((w, x, y, z), axis=0), cube, valid)


def high_angle(p, q):
    a, b, c, d = p
    e, f, g, h = q
    w = a * e + b * f + c * g + d * h
    x = a * f - b * e + (d * g - c * h)
    y = a * g - c * e + (b * h - d * f)
    z = a * h - d * e + (c * f - b * g)
    return cubic_max(w, x, y, z) <= COS_HAGB


def select(field, sl):
    q, c, v = field
    return q[(slice(None),) + sl], c[sl], v[sl]


def edges(left, right):
    a, ca, va = left
    b, cb, vb = right
    h = high_angle(a, b) & va & vb
    return h, h & (ca | cb)


def axis_counts(field, axis):
    left = [slice(None)] * 3
    right = left.copy()
    left[axis] = slice(None, -1)
    right[axis] = slice(1, None)
    h, c = edges(select(field, tuple(left)), select(field, tuple(right)))
    return np.array([h.sum(), c.sum()], dtype=np.int64)


def lengths(shape, spacing):
    sizes = np.array(shape)
    return np.prod(sizes) * (sizes - 1) / sizes * np.asarray(spacing) / 1000


def density(field, spacing):
    counts = np.array([axis_counts(field, d) for d in range(3)])
    return counts / lengths(field[1].shape, spacing)[:, None]


def shifts(field):
    z, y, x = field[1].shape
    left = select(field, np.s_[:-1, 1:-1, 1:-1])
    out = np.empty((z - 1, 9), dtype=np.int64)
    for k, (dy, dx) in enumerate(SHIFTS):
        right = select(field, np.s_[1:, 1 + dy : y - 1 + dy, 1 + dx : x - 1 + dx])
        out[:, k] = edges(left, right)[0].sum(axis=(1, 2))
    return out
