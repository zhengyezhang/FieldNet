import argparse
import ctypes as ct
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

from auxmap import HERE, AUX, getnet
from crystal import edge, scale
from design import lattice, strata
from estimate import sampled, moments
from predict import infer

SHAPE = (80, 96, 96)
MASK = lattice(SHAPE, 16)
BLOCK = strata(SHAPE, 8)
DELTA = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
METRICS = {
    "in718": [("H_D", 1, [1, -.5, -.5]), ("S_D", 4, [1, -.5, -.5])],
    "ti64": [("I_A", 2, [0, -1, 1]), ("I_D", 2, [1, -.5, -.5]), ("I_M", 2, [1/3]*3)],
}


def native():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "fast.so")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                        "-pthread", "-shared", "-fPIC", HERE / "fast.cpp", "-o", path], check=True)
        lib = ct.CDLL(path)
    lib.compact.argtypes = [ct.c_int]*2 + [ct.c_void_p]*8
    lib.reset_map.argtypes = [ct.c_void_p]
    lib.reset_map.restype = None
    return lib


def shifts(key):
    nickel = key == "in718"
    rng = np.random.default_rng(60366 + nickel)
    moves = np.array([np.where(rng.random(80) < .25, rng.integers(1, 5, 80), 0)
                      for _ in range(544)])
    rng = np.random.default_rng(8782 + nickel)
    grouped = np.zeros((3, 1024, 80), dtype=int)
    for i in range(1024):
        for j, length in enumerate((1, 4, 80)):
            n = 80 // length
            grouped[j, i] = np.repeat(np.where(rng.random(n) < .25, rng.integers(1, 5, n), 0), length)
    return moves, grouped


def shifted(halo, move):
    z, y, x = np.ogrid[:80, :96, :96]
    sy, sx = 1 + DELTA[move].T
    indices = z, y + sy[:, None, None], x + sx[:, None, None]
    return dict(quat=halo["quat"][indices], phase=halo["phase"][indices],
                spacing=halo["spacing"], hex=int(halo["hex"]))


def reference(halo, metrics):
    layers = np.arange(80)
    table = np.zeros((80, 5, 5, len(metrics)))
    for a in range(5):
        for b in range(5):
            move = np.where(layers % 2, b, a)
            data = shifted(halo, move)
            events = edge(data).reshape(80, -1, 3)
            for k, (_, bit, weights) in enumerate(metrics):
                counts = ((events & bit) > 0).sum(axis=1)
                table[layers, move, move[::-1], k] = counts @ (scale(data) * 1000 * weights)
    return table / MASK.size


def census(table, moves):
    following = np.concatenate([moves[..., 1:], moves[..., -1:]], axis=-1)
    return table[np.arange(80), moves, following].sum(axis=-2)


def reconstruct(lib, net, data, cache):
    p = np.ascontiguousarray(np.where(MASK, data["phase"], -1), "i1")
    q = np.ascontiguousarray(np.where(MASK[..., None], data["quat"], 0.), "f")
    reps = np.zeros((MASK.size, 4), "i")
    ids = np.zeros(MASK.size, "i")
    g = np.zeros((MASK.size, 9, 9, 9), "i1")
    dist = np.zeros((MASK.size, 4), "f")
    ph = np.zeros((MASK.size, 4), "i1")
    arrays = [p, q, MASK, reps, ids, g, dist, ph]
    n = lib.compact(len(cache), data["hex"], *[a.ctypes.data for a in arrays])
    if n:
        norm = np.log(data["spacing"])
        logits = infer(net, g[:n], dist[:n], ph[:n], norm - norm.mean(), next(net.parameters()).device)
        cache = np.r_[cache, logits[:, 0].argmax(1).astype("i1")]
    pred = reps[np.arange(len(ids)), cache[ids]]
    assert MASK.ravel()[pred].all() and np.array_equal(pred[MASK.ravel()], np.flatnonzero(MASK))
    return pred, cache


def study(key, lib, net):
    metrics = METRICS[key]
    moves, grouped = shifts(key)
    totals = np.zeros((32, 32, len(metrics), 3))
    table = np.zeros((80, 5, 5, len(metrics)))
    for w in range(5):
        name = key + ("_" + str(w) if w else "")
        with np.load(HERE.parent / "ebsd" / "cache" / f"{name}_halo.npz") as archive:
            halo = dict(archive)
        assert halo["phase"].shape == (80, 98, 98) and (halo["phase"] > 0).all()
        table += reference(halo, metrics) / 5
        sp = np.array(halo["spacing"], "f", copy=True)
        sp /= np.exp(np.mean(np.log(sp)))
        lib.reset_map(sp.ctypes.data)
        cache = np.zeros(1, dtype="i1")
        rng = np.random.default_rng(33810 + w + (key == "in718") * 10)
        counts = np.zeros_like(totals)
        for j, move in enumerate(moves[512:]):
            data = shifted(halo, move)
            pred, cache = reconstruct(lib, net, data, cache)
            truth, estimate = edge(data), edge(data, pred)
            draws = BLOCK[np.arange(len(BLOCK)), rng.integers(0, BLOCK.shape[1], size=(32, 2, len(BLOCK)))]
            for k, (_, bit, weights) in enumerate(metrics):
                v = np.array(weights) * scale(data) * 1000
                y = np.ascontiguousarray(((truth & bit) > 0) @ v)
                x = (((estimate & bit) > 0) @ v).reshape(SHAPE)
                x = gaussian_filter(x, 1, mode="reflect").ravel()
                mu, _, _, vx, _, _ = moments(y, x, BLOCK)
                sample = sampled(y, x, draws, vx)
                counts[j, :, k, 0] = mu / 5
                counts[j, :, k, 1] = sample[:, 1] / 5
                counts[j, :, k, 2] = sample[:, 2] / 25
        np.save(AUX / f"motion_{name}.npy", counts)
        totals += counts
        print(name, flush=True)
    native_value = table[:, 0, 0].sum(0)
    dense = census(table, moves)
    np.testing.assert_allclose(totals[:, 0, :, 0], dense[512:], atol=1e-7)
    np.save(AUX / f"motion5_{key}.npy", totals)
    return native_value, dense[:512], census(table, grouped), totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=torch.get_default_device())
    args = parser.parse_args()
    AUX.mkdir(exist_ok=True)
    lib = native()
    net = getnet("field61", args.device)
    summary, errors, correlations = [], [], []
    for key, metrics in METRICS.items():
        native_value, calibration, grouped, draws = study(key, lib, net)
        for i, (label, _, _) in enumerate(metrics):
            native_mean = native_value[i]
            for length, values in zip((1, 4, 80), grouped[:, :, i]):
                correlations.append(dict(
                    volume=key, estimand=label, group_planes=length, scenario_p=.25,
                    n=len(values), native=native_mean, mean=values.mean(), offset=values.mean()-native_mean,
                    sd=values.std(ddof=1), low=np.quantile(values, .025), high=np.quantile(values, .975)
                ))
            offset = calibration[:, i].mean() - native_mean
            sigma = calibration[:, i].std(ddof=1)
            mu, est, var = draws[:, :, i].transpose(2, 0, 1)
            se = np.sqrt(np.maximum(var, 0))
            joint = np.hypot(se, sigma)
            def coverage(error, scale):
                return 100 * np.mean(np.abs(error) <= 1.96 * scale)
            summary.append(dict(
                metric=label, native=native_mean, shifted=mu[:, 0].mean(), estimated=est.mean(),
                bias_calibration=offset, sd_registration=sigma, sd_design=np.mean(se**2)**.5,
                cover_shift=coverage(est-mu, se), cover_native=coverage(est-native_mean, se),
                cover_varonly=coverage(est-native_mean, joint),
                cover_scenario=coverage(est-native_mean-offset, joint)
            ))
            if label in ("H_D", "I_D"):
                for k in (1, 2, 4, 8, 16, 32):
                    extra = est.var(axis=1, ddof=1) * (1/k - 1/32)
                    row = dict(metric=label, repeats=k)
                    for target, truth in [("archived", native_mean), ("displaced", mu[:, 0])]:
                        row[target] = np.sqrt(np.mean((est.mean(1) - truth)**2 + extra))
                    errors.append(row)
    pd.DataFrame(summary).to_csv(HERE / "paired_coverage_percent.csv", index=False)
    pd.DataFrame(errors).to_csv(HERE / "repeat_rmse.csv", index=False)
    pd.DataFrame(correlations).to_csv(HERE / "motion_correlation.csv", index=False)


if __name__ == "__main__":
    main()
