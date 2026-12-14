import numpy as np


def lattice(shape, den):
    z, y, x = np.ogrid[tuple(slice(n) for n in shape)]
    even = (z % 2 == 0) & (y % 2 == 0) & (x % 2 == 0)
    if den == 4:
        return even | ((z % 2 == 1) & (y % 2 == 1) & (x % 2 == 1))
    if den == 8:
        return even
    if den == 16:
        return even & ((z + y + x) % 4 == 0)
    if den == 32:
        return even & (z % 4 == y % 4) & (z % 4 == x % 4)
    raise ValueError(den)


def strata(shape, den):
    cell = {4: (4, 4, 4), 8: (4, 4, 8), 16: (4, 8, 8)}[den]
    assert all(n % s == 0 for n, s in zip(shape, cell))
    ids = np.arange(np.prod(shape), dtype=np.int32)
    return (
        ids.reshape([j for n, s in zip(shape, cell) for j in (n // s, s)])
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(-1, 16 * den)
    )


def origins(block, rng, count=2):
    rows = np.arange(len(block))
    draws = []
    for k in range(count):
        pos = rng.integers(block.shape[1] - k, size=len(rows))
        if k:
            for p in np.sort(draws, axis=0):
                pos += pos >= p
        draws.append(pos)
    return block[rows[:, None], np.stack(draws, 1)]


def add_stars(mask, ids):
    mask.flat[ids] = True
    for j, (step, n) in enumerate(
        zip((mask.shape[1] * mask.shape[2], mask.shape[2], 1), mask.shape)
    ):
        ok = (ids // step) % n < n - 1
        mask.flat[ids[ok] + step] = True


def make(shape, den, kind, seed=0):
    rng = np.random.default_rng(seed)
    target = int(np.prod(shape)) // den
    m = np.zeros(shape, bool)
    if kind == "plane":
        m[den // 2 :: den] = True
    elif kind == "lattice":
        m = lattice(shape, den)
    elif kind in ("mixed", "stars"):
        if kind == "mixed":
            m = lattice(shape, den * 2)
        b = strata(shape, den)
        for _ in range(2 if kind == "mixed" else 4):
            add_stars(m, origins(b, rng, 1))
    elif kind != "random":
        raise ValueError(kind)
    rem = target - int(m.sum())
    if rem:
        m.flat[rng.choice(np.flatnonzero(~m), rem, replace=False)] = True
    assert m.sum() == target
    return m
