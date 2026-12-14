import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .crystal import CACHE
else:
    from crystal import CACHE

SOURCES = {
    "in100": ("in100_registered.npz", (0.25, 0.25, 0.25)),
    "zrnb": ("zrnb_registered.npz", (0.1, 0.15, 0.15)),
    "in718": ("in718.npz", (1.0, 1.0, 1.0)),
    "ti64": ("ti64.npz", (1.0, 0.6, 0.6)),
    "pure_fe": ("pure_fe_registered.npz", (3.5, 3.5, 3.5)),
    "e309l": ("e309l_registered.npz", (5.0, 5.0, 5.0)),
}
WINDOW = np.array([80, 96, 96])


def stage(name, quat, phase, spacing):
    if phase.ndim != 3 or quat.shape != phase.shape + (4,):
        raise ValueError(f"{name}: expected phase[z,y,x] and q[z,y,x,4]")
    CACHE.mkdir(exist_ok=True)
    use_halo = name in ("in718", "ti64")
    margin = np.array([0, 1, 1]) * int(use_halo)
    offsets = [(0, 0)]
    if use_halo:
        offsets += [(u, v) for u in (-1, 1) for v in (-1, 1)]
    for i, (u, v) in enumerate(offsets):
        stem = name + (f"_{i}" if i else "")
        start = (phase.shape - WINDOW) // 2 + [0, 96 * u, 96 * v]
        low, high = start - margin, start + WINDOW + margin
        if np.any(low < 0) or np.any(high > phase.shape):
            raise ValueError(f"{stem}: source does not contain the requested window")
        sl = tuple(slice(a, b) for a, b in zip(low, high))
        p = phase[sl].astype(np.int8)
        q = quat[sl].astype(np.float64)
        q[p == 0] = [1, 0, 0, 0]
        length = np.linalg.norm(q, axis=-1, keepdims=True)
        if not np.isfinite(length).all() or (length == 0).any():
            raise ValueError(f"{stem}: invalid quaternion at an indexed voxel")
        q = (q / length).astype(np.float32)
        meta = {"spacing": np.asarray(spacing, dtype=float), "hex": int(name in ("ti64", "zrnb"))}
        if use_halo:
            np.savez(CACHE / f"{stem}_halo.npz", quat=q, phase=p, **meta)
            q, p = q[:, 1:-1, 1:-1], p[:, 1:-1, 1:-1]
        np.savez(CACHE / f"{stem}.npz", quat=q, phase=p, start=start, **meta)


def prepare(folder, name):
    filename, spacing = SOURCES[name]
    with np.load(folder / filename) as d:
        if "spacing_um" in d:
            np.testing.assert_allclose(d["spacing_um"], spacing)
        stage(name, d["q"], d["phase"], spacing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    for key in args.names or SOURCES:
        if key not in SOURCES:
            parser.error(f"Unknown volume {key}. Expected one of {list(SOURCES)}")
        prepare(args.folder, key)
