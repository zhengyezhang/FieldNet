import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .crystal import CACHE
else:
    from crystal import CACHE


def offset(a, b):
    y, x = 0, 0
    for radius, step, s in [(80, 5, 6), (5, 1, 2)]:
        best = -1
        fixed = a[90:-90:s, 90:-90:s]
        for yy in range(y - radius, y + radius + 1, step):
            for xx in range(x - radius, x + radius + 1, step):
                moving = b[90 + yy : -90 + yy : s, 90 + xx : -90 + xx : s]
                dot = np.abs(np.einsum("ijk,ijk->ij", fixed, moving))
                score = np.count_nonzero(dot >= np.cos(np.deg2rad(5)))
                if score > best:
                    best = score
                    where = yy, xx
        y, x = where
    return where, best / dot.size


def prepare(archive):
    CACHE.mkdir(exist_ok=True)
    ids = list(range(145, 65, -1))
    fields = []
    origins = [[0, 0]]
    steps = []
    previous = None
    for fileid in ids:
        with io.BytesIO(
            subprocess.check_output(["unzip", "-p", str(archive), f"R3_mid_redo {fileid}.ctf"])
        ) as stream:
            header = [stream.readline().decode().rstrip() for _ in range(15)]
            nx, ny = [int(h.split()[-1]) for h in header[4:6]]
            steps.append(float(header[6].split()[-1]))
            assert steps[-1] == float(header[7].split()[-1]) and abs(steps[-1] - 0.1) < 0.00021
            raw = np.loadtxt(stream, usecols=(0, 4, 5, 6, 7, 9), dtype=np.float32)
        raw = raw.reshape(ny, nx, 6)[:, ::-1][:399, :440]
        valid = (raw[..., 0] == 1) & (raw[..., 1] == 0) & (raw[..., 5] > 0)
        fields.append((valid, raw[..., 2:5].copy()))
        a, b = np.deg2rad(raw[..., 2:4]).transpose(2, 0, 1)
        c = np.stack([np.sin(a) * np.sin(b), -np.cos(a) * np.sin(b), np.cos(b)], axis=-1)
        c[~valid] = 0
        if previous is not None:
            inc, _ = offset(previous, c)
            origins.append(np.add(origins[-1], inc))

        previous = c
    origins = np.array(origins)
    origins = origins - origins[40] + [(399 - 96) // 2, (440 - 96) // 2]
    phase = []
    euler = []
    for (m, e), (y, x) in zip(fields, origins):
        phase.append(m[y : y + 96, x : x + 96])
        euler.append(e[y : y + 96, x : x + 96])
    phase = np.stack(phase).astype("u1")
    assert phase.shape == (80, 96, 96)
    quat = Rotation.from_euler("ZXZ", np.stack(euler).reshape(-1, 3), degrees=True).as_quat(
        scalar_first=True, canonical=True
    )
    quat = quat.reshape(*phase.shape, 4).astype("f4")
    quat[phase == 0] = [1, 0, 0, 0]
    np.savez_compressed(CACHE / "r3.npz", quat=quat, phase=phase, spacing=[0.10, 0.10, 0.10], hex=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    prepare(parser.parse_args().archive)
