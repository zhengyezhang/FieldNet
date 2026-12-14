import argparse
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from source_data import CENTRAL, HERE, VOLUMES, checksum, read_window
from crystal import edge, scale
from experiment import score, zone
import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


def tolerant_pairs(reference, prediction):

    if not reference.any() or not prediction.any():
        return 0
    lookup = np.full(np.array(reference.shape) + 2, -1, np.int32)
    lookup[1:-1, 1:-1, 1:-1][reference] = np.arange(reference.sum(), dtype=np.int32)
    positions = np.ravel_multi_index(np.array(np.nonzero(prediction)) + 1, lookup.shape)
    steps = np.array(lookup.strides) // lookup.itemsize
    ids = lookup.ravel()[positions[:, None] + np.r_[0, steps, -steps]]
    i, j = np.nonzero(ids >= 0)

    n, m = len(positions), int(reference.sum())
    source, sink = n + m, n + m + 1
    rows = np.r_[np.full(n, source), i, n + np.arange(m)]
    cols = np.r_[np.arange(n), n + ids[i, j], np.full(m, sink)]
    graph = csr_matrix((np.ones(len(rows), np.int32), (rows, cols)), shape=(sink + 1, sink + 1))
    return int(maximum_flow(graph, source, sink, method="dinic").flow_value)


def match_test():
    src = np.zeros((5, 5, 5), bool)
    src[2, 2, 2] = True
    for points, expected in [
        ([(2, 2, 2)], 1),
        ([(2, 2, 3)], 1),
        ([(2, 3, 3)], 0),
        ([(2, 2, 1), (2, 2, 3)], 1),
        ([(0, 0, 0)], 0),
    ]:
        target = np.zeros_like(src)
        for q in points:
            target[q] = True
        assert tolerant_pairs(src, target) == expected
    a = np.zeros_like(src)
    b = np.zeros_like(src)
    a[0, 0, 0] = b[-1, 0, 0] = True
    assert tolerant_pairs(a, b) == 0
    a.fill(False)
    b.fill(False)
    a[2, 2, 1:3] = b[2, 2, 2:4] = True
    assert tolerant_pairs(a, b) == 2


def crossings(data, marks):
    out = {}
    for key, bit in (("H", 1), ("I", 2), ("S", 4)):
        z, y, x = ((marks & bit) > 0).mean(0) * scale(data) * 1000
        out.update(
            {
                key + "_D": z - (x + y) / 2,
                key + "_A": x - y,
                key + "_M": (x + y + z) / 3,
                key + "_X": x,
                key + "_Y": y,
                key + "_Z": z,
            }
        )
    return out


def nickel_roi(truth, predicted, shape):

    ref = ((truth & 4) != 0).reshape(*shape, 3)
    pred = ((predicted & 4) != 0).reshape(*shape, 3)
    centre = np.rint(np.median(np.array(np.nonzero(ref)[:3]), axis=1)).astype(int)
    size = np.array([40, 48, 48])
    start = np.clip(centre - size // 2, 0, np.array(shape) - size)
    roi = tuple(slice(a, a + b) for a, b in zip(start, size))
    a, b = ref[roi].copy(), pred[roi].copy()
    for j in range(3):
        idx = [slice(None)] * 3 + [j]
        idx[j] = -1
        a[tuple(idx)] = b[tuple(idx)] = False
    return {
        "S_detail_ref": int(a.sum()),
        "S_detail_pred": int(b.sum()),
        "S_detail_F1": 2 * (a & b).sum() / (a.sum() + b.sum()),
    }


def beta_scores(name, data, pred_phase, mask):

    phase = data["phase"]
    ref, n = label(phase == 2)
    pred, m = label(pred_phase == 2)
    inside = np.ones(n + 1, bool)
    inside[0] = False
    for axis in range(3):
        inside[np.take(ref, [0, -1], axis)] = False
    overlap = (ref > 0) & (pred > 0)
    pairs, intersection = np.unique(
        ref[overlap].astype("i8") * (m + 1) + pred[overlap], return_counts=True
    )
    i, j = np.divmod(pairs, m + 1)
    sizes = np.bincount(ref.ravel(), minlength=n + 1)
    pred_sizes = np.bincount(pred.ravel(), minlength=m + 1)
    iou = intersection / (sizes[i] + pred_sizes[j] - intersection)
    best = np.zeros(n + 1)
    np.maximum.at(best, i, iou)
    measured = np.bincount(ref[mask], minlength=n + 1)
    voxel_volume = data["spacing"].prod()
    objects = [
        {
            "name": name,
            "id": int(k),
            "voxels": int(sizes[k]),
            "volume_um3": sizes[k] * voxel_volume,
            "measured": int(measured[k]),
            "best_iou": float(best[k]),
            "recovered": int(best[k] > 0.5),
        }
        for k in np.flatnonzero(inside)
    ]
    return dict(
        beta_ref=int((ref > 0).sum()),
        beta_pred=int((pred > 0).sum()),
        beta_tp=int(overlap.sum()),
        beta_count=n,
        beta_pred_count=m,
        beta_interior=int(inside.sum()),
        beta_recovered=int((best[inside] > 0.5).sum()),
    ), objects


def evaluate(name, ids, data, mask):
    shape = mask.shape
    ids = np.asarray(ids).ravel()
    if (
        ids.dtype.kind not in "iu"
        or ids.size != mask.size
        or ids.min() < 0
        or ids.max() >= mask.size
    ):
        raise ValueError(f"{name}: invalid representative indices")
    ids = np.ascontiguousarray(ids, np.int32)
    if not mask.ravel()[ids].all() or not np.array_equal(ids[mask.ravel()], np.flatnonzero(mask)):
        raise ValueError(f"{name}: prediction changed a measured site or used a hidden source")
    ref = edge(data)
    boundary = zone(ref, shape)
    metrics, pred = score(data, ref, mask, ids, boundary)
    a = ((ref & 3) != 0).reshape(*shape, 3)
    b = ((pred & 3) != 0).reshape(*shape, 3)
    paired = sum(tolerant_pairs(a[..., j], b[..., j]) for j in range(3))
    tp = int((a & b).sum())
    nref, npred = int(a.sum()), int(b.sum())
    assert tp <= paired <= min(nref, npred)
    hidden = ((data["phase"] > 0) & ~mask).ravel()
    out = dict(
        name=name,
        measured=int(mask.sum()),
        mask_sha256=checksum(mask),
        prediction_sha256=checksum(ids),
        hidden_indexed=int(hidden.sum()),
        boundary_hidden=int((hidden & boundary).sum()),
        err=float(metrics["err"]),
        zone=float(metrics["zone"]),
        Bf1=float(metrics["Bf1"]),
        tolerant_f1=2 * paired / max(1, nref + npred),
        precision=tp / max(1, npred),
        recall=tp / max(1, nref),
        reference=nref,
        predicted=npred,
        exact=tp,
        paired=paired,
        Hf1=float(metrics["Hf1"]),
        If1=float(metrics["If1"]),
        Sf1=float(metrics["Sf1"]),
        phase_err=float(metrics["phase_err"]),
        err5=float(metrics["err5"]),
        err15=float(metrics["err15"]),
    )
    out.update({"ref_" + k: v for k, v in crossings(data, ref).items()})
    out.update(crossings(data, pred))
    out["measured_fraction_unindexed"] = float((data["phase"][mask] == 0).mean())
    out["predicted_fraction_unindexed"] = float((data["phase"].ravel()[ids] == 0).mean())
    out["reference_fraction_unindexed"] = float((data["phase"] == 0).mean())
    objects = []
    if name == "in718":
        out.update(nickel_roi(ref, pred, shape))
    if name.startswith("ti64"):
        details, objects = beta_scores(name, data, data["phase"].ravel()[ids].reshape(shape), mask)
        out.update(details)
    return out, objects


def save_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(rows, objects, centres=CENTRAL):
    by_name = {r["name"]: r for r in rows}
    out = {}
    if all(name in by_name for name in centres):
        out["seven" if centres == CENTRAL else "validation"] = {
            key: float(np.mean([by_name[n][key] for n in centres]))
            for key in (
                "err",
                "zone",
                "Bf1",
                "tolerant_f1",
                "precision",
                "recall",
                "phase_err",
                "err5",
                "err15",
            )
        }
    for family, keys in (("in718", ("H_D", "S_D")), ("ti64", ("I_M", "I_A", "I_D"))):
        names = [family] + [family + "_" + str(i) for i in range(1, 5)]
        if not all(name in by_name for name in names):
            continue
        group = [by_name[n] for n in names]
        stats = {
            prefix + k: float(np.mean([r[prefix + k] for r in group]))
            for k in keys
            for prefix in ("", "ref_")
        }
        if family == "ti64":
            for key in (
                "beta_count",
                "beta_interior",
                "beta_recovered",
                "beta_ref",
                "beta_pred",
                "beta_tp",
            ):
                stats[key] = int(sum(r[key] for r in group))
            stats["beta_volume_ratio"] = stats["beta_pred"] / stats["beta_ref"]
            stats["beta_reference_fraction"] = stats["beta_ref"] / (5 * 80 * 96 * 96)
            stats["beta_predicted_fraction"] = stats["beta_pred"] / (5 * 80 * 96 * 96)
            stats["beta_mean_iou"] = float(np.mean([o["best_iou"] for o in objects]))
            stats["beta_median_iou"] = float(np.median([o["best_iou"] for o in objects]))
            stats["beta_40_iou"] = next(
                o["best_iou"] for o in objects if o["name"] == "ti64_2" and o["id"] == 40
            )
            stats["interphase_density_ratio"] = stats["I_M"] / stats["ref_I_M"]
        out[family + "_five"] = stats
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--den", type=int, default=8, choices=(4, 8, 16))
    parser.add_argument(
        "--val", action="store_true", help="Evaluate the held-out IN100 and Zr-Nb slabs"
    )
    args = parser.parse_args()
    path = args.directory
    match_test()
    metrics, objects = [], []
    centres = CENTRAL
    if args.val:
        if args.den != 8:
            parser.error("Validation mode requires 1/8.")
        sys.path.insert(0, str(HERE.parent))
        from data import DEVS, load

        centres = tuple(DEVS)
    for name in centres if args.val else VOLUMES:
        f = path / f"{name}.npy"
        if not f.is_file():
            continue
        if args.val:
            data, mask = load(name, "val", args.repeat)
            data["hex"] = int(data["hex"])
        else:
            data, mask = read_window(name, args.repeat, args.den)
        row, beta = evaluate(name, np.load(f, allow_pickle=False), data, mask)
        metrics.append(row)
        objects.extend(beta)
        print(name, *(f"{row[k]:.6f}" for k in ("err", "zone", "Bf1", "tolerant_f1")), flush=True)
    if not metrics:
        parser.error(f"No predictions found in {path}")
    save_csv(path / "metrics.csv", metrics)
    if objects:
        save_csv(path / "beta_objects.csv", objects)
    stats = summarize(metrics, objects, centres)
    stats.update(repeat=args.repeat, denominator=args.den, windows=len(metrics))
    text = json.dumps(stats, indent=2, allow_nan=False)
    (path / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
