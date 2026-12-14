from data import HERE, load, TEST
import pandas as pd
import numpy as np
import json
from hashlib import sha256


def paths(rep):
    x = {
        "FieldNet": "rich_test" if rep == 0 else f"rich_r{rep}",
        "FieldNet constrained": f"pair{rep}",
    }
    if rep == 0:
        x["FieldNet frozen"] = "frozen"
    return x


def aggregate():
    runs = []
    mats = []
    details = []
    for rep in range(3):
        for method, folder in paths(rep).items():
            src = HERE / folder
            if not (src / "summary.json").exists():
                continue
            summary = json.loads((src / "summary.json").read_text())
            assert summary["repeat"] == rep and summary["denominator"] == 8
            tab = pd.read_csv(src / "metrics.csv").set_index("name")
            assert set(TEST).issubset(tab.index)
            for k in tab.index:
                d, m = load(k, "test", rep)
                pred = np.load(src / (k + ".npy"))
                assert sha256(m.tobytes()).hexdigest() == tab.loc[k, "mask_sha256"]
                assert sha256(pred.tobytes()).hexdigest() == tab.loc[k, "prediction_sha256"]
                assert (
                    m.sum() == 92160
                    and m.ravel()[pred].all()
                    and np.array_equal(pred[m.ravel()], np.flatnonzero(m))
                )
                p = d["phase"].ravel()
                unindexed = (p == 0) & (~m.ravel())
                missed = (unindexed & (p[pred] > 0)).sum()
                valid_error = round(tab.loc[k, "err"] * tab.loc[k, "hidden_indexed"])
                tab.loc[k, "all_state_error"] = (valid_error + missed) / (~m).sum()
                tab.loc[k, "void_missed"] = missed
                tab.loc[k, "void_spurious"] = ((p > 0) & (p[pred] == 0)).sum()
            head = dict(method=method, rep=rep)
            runs.append(
                dict(
                    **head,
                    **summary["seven"],
                    all_state_error=tab.loc[TEST, "all_state_error"].mean(),
                )
            )
            details.append(tab.reset_index().assign(**head))
            if "ti64_five" in summary:
                mats.append(dict(**head, **summary["in718_five"], **summary["ti64_five"]))
    a, b, c = pd.DataFrame(runs), pd.DataFrame(mats), pd.concat(details, ignore_index=True)
    a.to_csv(HERE / "seven.csv", index=False)
    b.to_csv(HERE / "materials.csv", index=False)
    c.to_csv(HERE / "all_windows.csv", index=False)
    print(
        a[["method", "rep", "err", "zone", "Bf1", "tolerant_f1", "all_state_error"]]
        .round(6)
        .to_string(index=False)
    )
    print(
        b[["method", "rep", "H_D", "S_D", "I_M", "I_A", "I_D", "beta_recovered", "beta_mean_iou"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    aggregate()
