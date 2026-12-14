import argparse
import io
import re
import zipfile
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import center_of_mass, gaussian_filter, label
from scipy.spatial.transform import Rotation

if __package__:
    from .prepare import SOURCES, stage
else:
    from prepare import SOURCES, stage


def quaternions(euler, degrees=False):
    angles = euler.reshape(-1, 3)
    q = (
        Rotation.from_euler("ZXZ", angles, degrees=degrees)
        .as_quat(scalar_first=True)
        .astype(np.float32)
    )
    q[q[:, 0] < 0] *= -1
    return q.reshape(*euler.shape[:-1], 4)


def translate(array, shifts):
    h, w = array.shape[1:3]
    for plane, (dy, dx) in zip(array, shifts):
        src = np.s_[max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)]
        dst = np.s_[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)]
        data = plane[src].copy()
        plane.fill(0)
        plane[dst] = data


def register(q, p, contrast):
    from skimage.registration import phase_cross_correlation

    valid = (p > 0) & np.isfinite(q).all(-1)
    p[~valid] = 0
    contrast = contrast.astype(np.float32)
    contrast[~valid] = 0
    low, high = np.quantile(contrast[valid], [0.02, 0.98])
    contrast = np.clip((contrast - low) / max(high - low, 1e-6), 0, 1)
    contrast = np.stack([gaussian_filter(layer, 0.8) for layer in contrast])
    shifts = np.zeros((len(contrast), 2), int)
    for k in range(1, len(contrast)):
        delta, _, _ = phase_cross_correlation(
            contrast[k - 1], contrast[k], upsample_factor=1, normalization=None
        )
        if np.max(np.abs(delta)) <= 0.15 * min(p.shape[1:]):
            shifts[k] = delta.astype(int)
    shifts = shifts.cumsum(0)
    shifts -= shifts[len(shifts) // 2]
    translate(q, shifts)
    translate(p, shifts)


def in100(path):
    with h5py.File(path) as f:
        c = f["DataStructure/DataContainer/CellData"]
        q = quaternions(c["EulerAngles"][:])
        p = c["Phases"][..., 0]
        p[~(c["Confidence Index"][..., 0] >= 0)] = 0
        register(q, p, c["Image Quality"][..., 0])
    return q, p


def zrnb(path):
    with zipfile.ZipFile(path) as z:
        names = [
            key
            for key in z.namelist()
            if key.endswith(".ctf") and not Path(key).name.startswith("._") and "Slice " in key
        ]
        names.sort(key=lambda key: int(re.search(r"Slice (\d+)", key).group(1)))
        assert len(names) == 441
        q = np.empty((441, 333, 333, 4), np.float32)
        p = np.empty(q.shape[:-1], np.int16)
        contrast = np.empty_like(p)
        for i, key in enumerate(names):
            lines = z.read(key).decode().splitlines()
            start = next(j for j, line in enumerate(lines) if line.startswith("Phase\tX\tY"))
            raw = np.loadtxt(io.StringIO("\n".join(lines[start + 1 :])), dtype=np.float32).reshape(
                333, 333, 11
            )
            q[i] = quaternions(raw[..., 5:8], degrees=True)
            p[i] = np.where(raw[..., 4] == 0, raw[..., 0], 0)
            contrast[i] = raw[..., 9]
    register(q, p, contrast)
    return q, p


def ti64(path):
    with h5py.File(path) as f:
        c = f["DataContainers/ImageDataContainer/CellData"]
        q = c["Quaternions"][:][..., [3, 0, 1, 2]]
        q[..., 1:] *= -1
        q[q[..., 0] < 0] *= -1
        q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-20)
        p = c["Phases"][..., 0]
        p[~np.isfinite(q).all(axis=-1)] = 0
    return q, p


def nickel_arrays(euler, phase, features):
    shape = tuple(euler.shape[:3])
    if shape != (526, 420, 549):
        raise ValueError(f"Unexpected IN718 grid {shape}")
    q = np.empty((*shape, 4), np.float32)
    p = np.empty(shape, np.int16)
    for i in range(shape[0]):
        q[i] = quaternions(euler[i])
        p[i] = phase[i].reshape(shape[1:])
        p[i][(features[i].reshape(shape[1:]) <= 0) | ~np.isfinite(q[i]).all(-1)] = 0
    return q, p


def in718(path):
    if path.is_dir():
        shape = (526, 420, 549)
        euler = np.memmap(path / "EulerAngles.bin", dtype="<f4", mode="r", shape=(*shape, 3))
        p = np.memmap(path / "Phases.bin", dtype="<i4", mode="r", shape=shape)
        feature = np.memmap(path / "FeatureIds.bin", dtype="<i4", mode="r", shape=shape)
        return nickel_arrays(euler, p, feature)
    with h5py.File(path) as f:
        cells = next(
            group["CellData"]
            for group in f["DataContainers"].values()
            if "CellData" in group and "EulerAngles" in group["CellData"]
        )
        return nickel_arrays(cells["EulerAngles"], cells["Phases"], cells["FeatureIds"])


def steel(path):
    with h5py.File(path) as f:
        ids = sorted((key for key in f if key.isdigit()), key=int)
        shape = (len(ids), int(f["Max Y Points"][0]), int(f["Max X Points"][0]))
        q = np.zeros((*shape, 4), np.float32)
        p = np.zeros(shape, np.int16)
        centres = []
        for i, key in enumerate(ids):
            layer = f[key]
            h, w = int(layer["Header/YCells"][0]), int(layer["Header/XCells"][0])

            def field(name):
                return layer[f"Data/{name}"][:].reshape(h, w)

            angles = np.stack([field(f"Euler{j}") for j in (1, 2, 3)], axis=-1)
            phase = field("Phase")
            valid = (
                (phase > 0) & (field("Error") < 3) & (field("BC") > 0) & np.isfinite(angles).all(-1)
            )
            q[i, :h, :w] = quaternions(angles, degrees=True)
            p[i, :h, :w] = np.where(valid, phase, 0)
            components, _ = label(valid)
            sizes = np.bincount(components.ravel())
            sizes[0] = 0
            centres.append(center_of_mass(components == sizes.argmax()))
    centres = np.array(centres)
    shifts = np.rint(centres[len(centres) // 2] - centres).astype(int)
    translate(q, shifts)
    translate(p, shifts)
    return q, p


READERS = {
    "in100": in100,
    "zrnb": zrnb,
    "in718": in718,
    "ti64": ti64,
    "pure_fe": steel,
    "e309l": steel,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=READERS)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    q, p = READERS[args.name](args.path)
    stage(args.name, q, p, SOURCES[args.name][1])
