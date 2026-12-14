from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "fieldnet"), str(HERE.parent / "ebsd")]

from probe_stats import estimates


def axis_value(d, k):
    z, y, x = d
    return {"m": (z + y + x) / 3, "d": z - (y + x) / 2, "a": x - y}[k]


def main():
    records = []
    for material, codes in [("in718", ["Hd", "Sd"]), ("ti64", ["Im", "Ia", "Id"])]:
        paired = pd.read_csv(HERE / "aux" / f"paired_{material}.csv")
        windows = [material] + [f"{material}_{i}" for i in range(1, 5)]
        for rep in range(32):
            counts = [estimates(name, rep) for name in windows]
            for code in codes:
                key, axis = code
                subset = paired[(paired.mark == key) & (paired.axis == axis) & (paired.rep == rep)]
                subset = subset.set_index("window").loc[windows]
                direct = [axis_value(d[key], axis) for d in counts]
                np.testing.assert_allclose(subset.direct * 1000, direct, atol=1e-8)
                row = dict(material=material, code=code, rep=rep)
                for column in ("ref", "direct", "corrected"):
                    row[column] = subset[column].mean() * 1000
                row["pair"] = np.mean([axis_value(d["pair_" + key], axis) for d in counts])
                records.append(row)
            print(material, rep, flush=True)
    pd.DataFrame(records).to_csv(HERE / "count32.csv", index=False)


if __name__ == "__main__":
    main()
