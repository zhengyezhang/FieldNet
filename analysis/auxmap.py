import argparse
from pathlib import Path
import sys
from zlib import crc32

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
FIELD = HERE.parent / "fieldnet"
AUX = HERE / "aux"
sys.path[:0] = [str(FIELD), str(HERE.parent / "ebsd")]

from data import TEST, load
from predict import decode, getnet
from design import lattice
from crystal import edge
from estimate import run


def one(name, b, net):
    data, _ = load(name)
    data["hex"] = int(data["hex"])
    mask = lattice(data["phase"].shape, 2 * b)
    pred, _ = decode(data, mask, net, next(net.parameters()).device)
    assert mask.ravel()[pred].all()
    np.save(AUX / f"{name}_b{b}.npy", pred)
    truth, estimate = edge(data), edge(data, pred)
    rows, draws = [], {}
    seed = crc32(name.encode()) * 100000 + 1000 * b
    widths = (1, 0, .5, 2, 4) if b == 8 and name in TEST else (1,)
    for width in widths:
        summary, samples = run(
            data, truth, estimate, name, b, 512 if width == 1 else 0,
            seed, aux="FieldNet", width=width
        )
        rows.extend(summary)
        draws.update(samples)
    pd.DataFrame(rows).to_csv(AUX / f"survey_{name}_{b}.csv", index=False)
    np.savez(AUX / f"draw_{name}_{b}.npz", **draws)
    print(name, b, flush=True)


def paired(material):
    maps = pd.read_csv(FIELD / "all_windows.csv")
    maps = maps[maps.method == "FieldNet"]
    marks = "HS" if material == "in718" else "HI"
    rows = []
    for name in [material] + [f"{material}_{i}" for i in range(1, 5)]:
        window = maps[maps.name == name].set_index("rep")
        assert sorted(window.index) == [0, 1, 2]
        survey = pd.read_csv(AUX / f"survey_{name}_8.csv")
        refs = survey[survey.width == 1].set_index(["mark", "axis"])["ref"]
        with np.load(AUX / f"draw_{name}_8.npz") as archive:
            draws = {k: archive[k] for k in archive.files}
        for rep in range(32):
            for mark in marks:
                for axis in "zyxmda":
                    direct, corrected, variance = draws[mark + axis][rep]
                    field = f"{mark}_{axis.upper()}"
                    value = window.at[rep, field] / 1000 if rep < 3 else np.nan
                    rows.append(dict(
                        window=name, rep=rep, mark=mark, axis=axis,
                        ref=refs.at[(mark, axis)], map=value, direct=direct,
                        corrected=corrected, var=variance
                    ))
    pd.DataFrame(rows).to_csv(AUX / f"paired_{material}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=torch.get_default_device())
    parser.add_argument("--initial-device")
    args = parser.parse_args()
    AUX.mkdir(exist_ok=True)
    model = getnet("field61", args.initial_device or args.device)
    for window in ["in718"] + [f"in718_{i}" for i in range(1, 5)]:
        one(window, 8, model)
    paired("in718")
    one("ti64", 8, model)
    if args.initial_device and args.initial_device != args.device:
        model = getnet("field61", args.device)
    for i in range(1, 5):
        one(f"ti64_{i}", 8, model)
    paired("ti64")
    for key in TEST:
        if key not in ("in718", "ti64"):
            one(key, 8, model)
    for denominator in (4, 16):
        for key in TEST:
            one(key, denominator, model)
