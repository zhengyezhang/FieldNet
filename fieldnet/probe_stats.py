from zlib import crc32

import numpy as np

from data import BASE, DEVS, OFFSETS, TEST, SHEETS
from design import add_stars, lattice, origins, strata
from crystal import marks

EVENTS = {"H": 1, "I": 2, "S": 4}


def sampling_plan(name, rep):
    if name in DEVS:
        shape = (16, 96, 96)
        seed = 82583 + rep + 100 * DEVS.index(name)
    elif name in TEST + OFFSETS + SHEETS:
        shape = (80, 96, 96)
        seed = crc32(name.encode()) * 100000 + 8000 + rep
    else:
        raise ValueError(f"Unknown test or validation window: {name}")
    blocks = strata(shape, 8)
    rng = np.random.default_rng(seed)

    draws = np.stack([origins(blocks, rng, 1).ravel() for _ in range(2)])
    grid = lattice(shape, 16)
    observed = grid.copy()
    add_stars(observed, draws.ravel())
    return blocks, draws, grid, observed


def measured_marks(name, observed):

    flat = np.flatnonzero(observed)
    rows = flat + (64 * 96 * 96 if name in DEVS else 0)
    q = np.zeros((len(rows) + 1, 4), dtype=np.float64)
    p = np.zeros(len(rows) + 1, dtype=np.int8)
    with np.load(BASE / "cache" / f"{name}.npz") as archive:
        p[1:] = archive["phase"].reshape(-1)[rows]
        q[1:] = archive["quat"].reshape(-1, 4)[rows]
        spacing = archive["spacing"].astype(np.float64)
        hex_phase = int(archive["hex"])
    valid = p > 0
    q[valid] /= np.linalg.norm(q[valid], axis=1, keepdims=True)
    ids = np.zeros(observed.size, dtype=np.int32)
    ids[flat] = np.arange(1, len(flat) + 1, dtype=np.int32)
    return marks(q, p, hex_phase, observed.shape, ids), spacing


def covering_blocks(ids, shape, block_of):

    steps = np.array([shape[1] * shape[2], shape[2], 1])
    xyz = np.array(np.unravel_index(ids, shape)).T
    pred = ids[:, None] - steps
    return np.column_stack((block_of[ids], np.where(xyz > 0, block_of[pred], -1)))


def miss_probability(cover, block_size):

    probability = np.ones(len(cover))
    for j in range(cover.shape[1]):
        block = cover[:, j : j + 1]
        first = (block[:, 0] >= 0) & ~(cover[:, :j] == block).any(axis=1)
        count = (cover[:, j:] == block).sum(axis=1)
        probability[first] *= (1.0 - count[first] / block_size) ** 2
    return probability


def pair_inclusion(left, axis, blocks, grid, block_of):

    step = grid.strides[axis] // grid.itemsize
    right = left + step
    a = covering_blocks(left, grid.shape, block_of)
    b = covering_blocks(right, grid.shape, block_of)

    union = np.column_stack((a, np.delete(b, axis + 1, axis=1)))
    m = blocks.shape[1]
    pa = miss_probability(a, m) * ~grid.flat[left]
    pb = miss_probability(b, m) * ~grid.flat[right]
    pab = miss_probability(union, m) * ~(grid.flat[left] | grid.flat[right])
    return 1 - pa - pb + pab


def estimates(name, rep=0, *, pairs=True):
    blocks, draws, grid, observed = sampling_plan(name, rep)
    edges, spacing = measured_marks(name, observed)
    dims = np.array(grid.shape)
    total_length = (grid.size // dims) * (dims - 1) * spacing / 1000
    inside = np.array(np.unravel_index(draws.ravel(), grid.shape)).T < dims - 1
    result = {
        "length_mm": total_length,
        "sampled_length_mm": inside.sum(axis=0) * spacing / 1000,
        "indexed_length_mm": ((edges[draws] & 128) > 0).sum((0, 1)) * spacing / 1000,
    }

    n = blocks.shape[0]
    for event, bit in EVENTS.items():
        y = ((edges[draws] & bit) != 0) * (grid.size / total_length)
        delta = y[0] - y[1]
        cov = (delta.T @ delta) / (4 * n * n)
        result[event] = y.mean((0, 1))
        result["cov_" + event] = cov
        result["var_" + event] = np.diag(cov)
    if pairs:
        block_of = np.empty(grid.size, dtype=np.int32)
        block_of[blocks] = np.arange(n)[:, None]
        pair_counts = np.zeros((len(EVENTS), 3))
        for axis in range(3):
            ids = np.flatnonzero(edges[:, axis] & 3)
            inclusion = pair_inclusion(ids, axis, blocks, grid, block_of)
            for j, bit in enumerate(EVENTS.values()):
                pair_counts[j, axis] = np.sum(((edges[ids, axis] & bit) != 0) / inclusion)
        for event, row in zip(EVENTS, pair_counts):
            result["pair_" + event] = row / total_length
    return result


def check():
    from design import make

    shape = (4, 4, 8)
    blocks = strata(shape, 8)
    grid = lattice(shape, 16)
    samples = np.array([grid.copy().ravel() for _ in range(grid.size)])
    for i in range(grid.size):
        add_stars(samples[i].reshape(shape), np.array([i]))
    observed = (samples[:, None, :] | samples[None, :, :]).reshape(-1, grid.size)
    for axis in range(3):
        ids = np.arange(grid.size)
        left = ids[np.unravel_index(ids, shape)[axis] < shape[axis] - 1]
        right = left + grid.strides[axis] // grid.itemsize
        actual = (observed[:, left] & observed[:, right]).mean(axis=0)
        calculated = pair_inclusion(left, axis, blocks, grid, np.zeros(grid.size, int))
        np.testing.assert_allclose(calculated, actual, atol=1e-14, rtol=0)
    print("Enumerated every pair of one-block draws and every admissible edge.")
    checks = 0
    for name in TEST + OFFSETS + DEVS:
        for rep in [0, 1, 2]:
            blocks, draws, grid, observed = sampling_plan(name, rep)
            if name in DEVS:
                seed = 82583 + rep + 100 * DEVS.index(name)
            else:
                seed = crc32(name.encode()) * 100000 + 8000 + rep
            mask = make(grid.shape, 8, "mixed", seed)
            assert mask.sum() == grid.size // 8 and np.all(mask[observed])
            stats = estimates(name, rep)
            for event in EVENTS:
                np.testing.assert_allclose(stats["cov_" + event], stats["cov_" + event].T)
                assert np.linalg.eigvalsh(stats["cov_" + event]).min() >= -1e-9
            reference = BASE / "results" / f"draw_{name}8.npz"
            if name in DEVS or not reference.is_file():
                continue
            with np.load(reference) as archive:
                for event in EVENTS:
                    if event + "z" not in archive:
                        continue
                    target = np.array([archive[event + ax][rep, 0] for ax in "zyx"]) * 1000
                    np.testing.assert_allclose(stats[event], target, atol=1e-9, rtol=0)
                    checks += 3
    print(f"Verified {checks} direct directional values and 51 sparse masks.")


if __name__ == "__main__":
    check()
