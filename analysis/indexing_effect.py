from pathlib import Path
import sys, numpy as np, pandas as pd, hashlib

here = Path(__file__).resolve().parent
base = here.parent
results = base / "fieldnet"
sys.path.insert(0, str(results))
from data import load
from predict import getnet, decode
from adapt import adapt
from crystal import arrays, compare

cache = base / "ebsd" / "cache"
rows = []
original = pd.read_csv(results / "all_windows.csv")
for i in range(5):
    name = f"ti64_{i}" if i else "ti64"
    final, mask = load(name, "test", 0)
    row = original[
        (original.name == name) & (original.rep == 0) & (original.method == "FieldNet")
    ].iloc[0]
    assert row.mask_sha256 == hashlib.sha256(mask.tobytes()).hexdigest()
    raw = dict(np.load(cache / f"raw_ti64_{i}.npz"))
    assert (raw["phase"] > 0).all() and (final["phase"] > 0).all()
    for stage, d in [("raw", raw), ("final", final)]:
        d["hex"] = 1
        if stage == "final":
            ids = np.load(results / "rich_test" / f"{name}.npy")
            assert hashlib.sha256(ids.tobytes()).hexdigest() == row.prediction_sha256
        else:
            fn = here / f"raw_{name}.npy"
            if not fn.exists():
                obs = {key: d[key] for key in ["phase", "quat", "hex", "spacing"]}
                net = adapt(getnet("field61", "cpu"), obs, mask, 320, void_weight=0.60)
                ids, _ = decode(obs, mask, net, "cpu", 1)
                np.save(fn, ids)
            ids = np.load(fn)
        assert mask.ravel()[ids].all() and np.array_equal(np.flatnonzero(mask), ids[mask.ravel()])
        q, p, h = arrays(d)
        bad = ~(compare(q, p, h, ids) <= 10)
        if stage == "final":
            np.testing.assert_allclose(bad[~mask.ravel()].mean(), row.err, atol=1.0e-14)
        for label, eligible in [
            ("all", ~mask),
            ("CI>=.01", ~mask & (raw["confidence"] >= 0.01)),
            ("CI>=.10", ~mask & (raw["confidence"] >= 0.10)),
        ]:
            valid = eligible.ravel()
            rows.append(
                dict(
                    window=i,
                    stage=stage,
                    support=label,
                    count=valid.sum(),
                    all_errors=bad[valid].sum(),
                    phase_errors=(p[ids[valid]] != p[valid]).sum(),
                    error10_pct=100 * bad[valid].mean(),
                    mask_hash=row.mask_sha256,
                    pred_hash=hashlib.sha256(ids.tobytes()).hexdigest(),
                )
            )
        print(name, stage, rows[-3]["error10_pct"], rows[-1]["error10_pct"], flush=True)
tab = pd.DataFrame(rows)
tab.to_csv(here / "cleanup_windows.csv", index=False)
summary = tab.groupby(["support", "stage"])[["all_errors", "count", "phase_errors"]].sum()
summary["error10_pct"] = 100 * summary.all_errors / summary["count"]
summary["phase_error_pct"] = 100 * summary.phase_errors / summary["count"]
summary.to_csv(here / "cleanup_aggregate.csv")
print(summary.to_string())
