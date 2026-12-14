import argparse
import csv
import shutil
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

if __package__:
    from .crystal import CACHE, RESULTS, cosines, rel
else:
    from crystal import CACHE, RESULTS, cosines, rel

full = {"IA": (540, 261, 488), "NoIA": (547, 261, 494)}
pitch = {"IA": (0.7597, 1.0, 0.7597), "NoIA": (0.75, 1.0, 0.75)}
size = np.array([80, 96, 96])


def extract(key, euler, feature, phases):
    assert tuple(euler.shape) == (*full[key], 3)
    for i, (u, v) in enumerate([(0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]):
        start = (np.asarray(full[key]) - size) // 2 + [160 * u, 64 * u * v, 144 * v]
        sl = tuple(slice(a, a + b) for a, b in zip(start, size))
        e = euler[sl]
        grain = feature[sl].reshape(size)
        good = (grain > 0) & np.isfinite(e).all(-1)
        assert np.all(phases[sl].reshape(size)[good] == 1)
        phase = good.astype("u1")
        q = Rotation.from_euler("ZXZ", e.reshape(-1, 3)).as_quat(scalar_first=True, canonical=True)
        q = q.reshape(*size, 4).astype("f4")
        q[~good] = [1, 0, 0, 0]

        name = key.lower() + (f"_{i}" if i else "")
        np.savez_compressed(
            CACHE / f"{name}.npz",
            quat=q,
            phase=phase,
            spacing=pitch[key],
            hex=0,
            grain=grain,
            start=start,
        )


BITS = (("H10", 1), ("H15", 2), ("H20", 4), ("H15cube", 8))


@njit
def events(q, shape):
    nc10, nc15, nc20 = np.cos(np.deg2rad(5.0)), np.cos(np.deg2rad(7.5)), np.cos(np.deg2rad(10.0))
    cube = np.empty(len(q), np.bool_)
    for i in range(len(q)):
        cube[i] = cosines(q[i], False) >= nc10
    code = np.zeros(len(q), np.uint16)
    for i in range(len(q)):
        for d, step in enumerate((shape[1] * shape[2], shape[2], 1)):
            if i // step % shape[d] == shape[d] - 1:
                continue
            j = i + step
            c = cosines(rel(q[i], q[j]), False)
            b = 0
            if c <= nc10:
                b |= 1
            if c <= nc15:
                b |= 2
                if cube[i] or cube[j]:
                    b |= 8
            if c <= nc20:
                b |= 4
            code[i] |= b << (4 * d)
    return code.reshape(shape), cube.reshape(shape)


def reduce_counts(key, name, code, cube, grain, origin, shape):
    sl = tuple(slice(int(a), int(a + b)) for a, b in zip(origin, shape))
    x = code[sl].copy()

    for i in range(3):
        np.moveaxis(x, i, 0)[-1] &= 4095 ^ (15 << (4 * i))
    count = np.bincount(x.ravel(), minlength=4096)
    n = int(np.prod(shape))
    assert count.sum() == n
    cube_count = int(np.count_nonzero(cube[sl]))
    g = grain[sl]
    rows = []
    for i, d in enumerate("zyx"):
        m = int(shape[i])
        length = pitch[key][i] * (m - 1) * (n // m)
        row = dict(
            name=key,
            region=name,
            axis=d,
            size=m,
            N=n,
            edges=(m - 1) * (n // m),
            pitch_um=pitch[key][i],
            total_length_um=length,
            valid_fraction=1,
            cube_count=cube_count,
            cube_fraction=cube_count / n,
        )
        for label, bit in BITS:
            k = int(count[((np.arange(4096) >> (4 * i)) & bit) != 0].sum())
            row[label + "_count"] = k
            row[label] = k / length
        metric = np.moveaxis(x, i, 0)[:-1]
        labels = np.moveaxis(g, i, 0)
        boundary = labels[:-1] != labels[1:]
        for label, bit in [("H15ID", 2), ("H15cubeID", 8)]:
            k = int(np.count_nonzero(((metric & (bit << (4 * i))) > 0) & boundary))
            row[label + "_count"] = k
            row[label] = k / length
        rows.append(row)
    return count, rows


def census(key, euler, feature, phases):
    shape = full[key]
    q = np.empty((*shape, 4), np.float64)
    for lo in range(0, shape[0], 8):
        sl = slice(lo, lo + 8)
        assert np.all(feature[sl] > 0)
        if phases is not None:
            assert np.all(phases[sl] == 1)
        e = euler[sl].reshape(-1, 3)
        assert np.isfinite(e).all()

        v = Rotation.from_euler("ZXZ", e).as_quat(scalar_first=True, canonical=True)
        v = v.astype(np.float32).astype(np.float64)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        q[sl] = v.reshape(q[sl].shape)
    code, cube = events(q.reshape(-1, 4), shape)

    sensitivity = tolerance_counts(key, q.reshape(-1, 4))
    del q
    grain = feature[...].reshape(shape)
    L = np.asarray(shape)
    inner = np.array([480, 224, 432])
    windows = [("full", [0, 0, 0], L), ("inner", (L - inner) // 2, inner)]
    for i, (u, v) in enumerate([(0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]):
        windows.append(("w" + str(i), (L - size) // 2 + [160 * u, 64 * u * v, 144 * v], size))
    h = {}
    rows = []
    for label, origin, s in windows:
        h[label], r = reduce_counts(key, label, code, cube, grain, origin, s)
        rows.extend(r)
    h["full_cube"] = np.bincount((code + 4096 * cube.astype("u2")).ravel(), minlength=8192)
    assert np.array_equal(h["full_cube"][:4096] + h["full_cube"][4096:], h["full"])

    np.savez_compressed(RESULTS / f"{key}_hist.npz", **h)
    write_rows(RESULTS / f"{key}_census.csv", rows)
    baseline = rows[0]
    match = next(r for r in sensitivity if r["cube_deg"] == 10 and r["H_deg"] == 15)
    assert match["cube_count"] == baseline["cube_count"]
    assert match["touch_count"] == baseline["H15cube_count"]
    return sensitivity


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


cube_degrees = (5, 7.5, 10, 12.5, 15)
edge_degrees = (10, 15, 20)


@njit
def count(q, layer, cc, hc):
    vf = np.zeros(len(cc), np.int64)
    edge = np.zeros(len(hc), np.int64)
    touch = np.zeros((len(cc), len(hc)), np.int64)
    for i in range(len(q)):
        c = cosines(q[i], False)
        for a in range(len(cc)):
            vf[a] += c >= cc[a]
        if i < layer:
            continue
        m = cosines(rel(q[i - layer], q[i]), False)
        if m > hc[0]:
            continue
        either = max(c, cosines(q[i - layer], False))
        for b in range(len(hc)):
            if m <= hc[b]:
                edge[b] += 1
                for a in range(len(cc)):
                    touch[a, b] += either >= cc[a]
    return vf, edge, touch


def tolerance_counts(key, q):
    nz, ny, nx = full[key]
    n, layer = nz * ny * nx, ny * nx
    length = (n - layer) * pitch[key][0]
    cc, hc = (np.cos(np.deg2rad(x) / 2) for x in (cube_degrees, edge_degrees))
    vf, edge, touch = count(q, layer, cc, hc)
    assert (np.diff(vf) >= 0).all() and (np.diff(touch, axis=0) >= 0).all()
    assert (np.diff(edge) <= 0).all() and (np.diff(touch, axis=1) <= 0).all()
    rows = []
    for a, c in enumerate(cube_degrees):
        for b, h in enumerate(edge_degrees):
            frac = vf[a] / n
            density = touch[a, b] / length
            rows.append(
                dict(
                    name=key,
                    cube_deg=c,
                    H_deg=h,
                    N=n,
                    length_um=length,
                    cube_count=vf[a],
                    H_count=edge[b],
                    touch_count=touch[a, b],
                    cube_fraction=frac,
                    H=edge[b] / length,
                    Htouch=density,
                    intensity=density / frac,
                )
            )
    return rows


def process(key, archive):
    CACHE.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryFile() as stream:
        name = next(n for n in z.namelist() if n.endswith(".dream3d"))
        with z.open(name) as source:
            shutil.copyfileobj(source, stream, 16 << 20)
        stream.seek(0)
        with h5py.File(stream, "r") as h:
            data = h["DataContainers/ImageDataContainer"]
            np.testing.assert_allclose(
                data["_SIMPL_GEOMETRY/SPACING"][:][::-1], pitch[key], rtol=1e-5
            )
            c = data["CellData"]
            fields = (key, c["EulerAngles"], c["FeatureIds"], c["Phases"])
            extract(*fields)
            rows = census(*fields)
            write_rows(RESULTS / f"{key}_sensitivity.csv", rows)
            return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    for key in args.names or full:
        if key not in full:
            parser.error("Expected IA or NoIA")
        process(key, args.folder / f"{key}.zip")
    if all((RESULTS / f"{key}_sensitivity.csv").is_file() for key in full):
        rows = []
        for key in full:
            with (RESULTS / f"{key}_sensitivity.csv").open() as f:
                rows.extend(csv.DictReader(f))
        write_rows(RESULTS / "cube_sensitivity.csv", rows)
