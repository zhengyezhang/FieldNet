import ctypes as ct
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .route import ROOT, neighbors, ptr, values

if __package__ and "." in __package__:
    from ..crystal import RESULTS, data, edge
    from ..design import make
    from ..experiment import offset, score, zone
else:
    from crystal import RESULTS, data, edge
    from design import make
    from experiment import offset, score, zone

conditions = [
    (kind, den) for kind in ("plane", "lattice", "random", "mixed", "stars") for den in (4, 8, 16)
] + [("lattice", 32)]


def matches(y, s):
    return (y[torch.arange(len(y)), s.argmax(1)] == 1).numpy()


@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "set.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-pthread",
                "-O3",
                "-fPIC",
                "-shared",
                ROOT / "pointset.cpp",
                "-o",
                path,
            ],
            check=True,
        )
        f = ct.CDLL(str(path)).pointset
        f.restype = None
        f.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 8
        return f


def inputs(data, mask, rows, supervise=False):
    ids, ix, sites, v = neighbors(mask, data["spacing"], rows)
    x = sites[ix] - v[:, None]
    r = np.linalg.norm(x, axis=-1, keepdims=True)
    x = np.concatenate([x, r], axis=-1) / r[:, -1:]
    c = np.empty((len(rows), 32), np.int8)
    y = np.full((len(rows), 8), -1, np.int8)
    keys = np.zeros((len(rows), 8), np.int32)
    args = (
        ix,
        *values(data, ids),
        c,
        keys,
        y,
        *(values(data, rows) if supervise else [None, None]),
    )
    native()(len(rows), int(data["hex"]), *map(ptr, args))
    return (torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(y)), ids[keys]


def sample(rng, sl, n):
    blocks = []
    for name in ("in100", "zrnb"):
        d = data(name)
        for k in ("phase", "quat"):
            d[k] = d[k][sl]
        for kind, den in conditions:
            m = make(d["phase"].shape, den, kind, int(rng.integers(10**9)))
            rows = rng.choice(np.flatnonzero(~m), n, replace=False)
            blocks.append(inputs(d, m, rows, True)[0])
    return [torch.cat(part, 0) for part in zip(*blocks)]


class Score(torch.nn.Module):
    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.embed = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 24), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(50, 32), nn.ReLU(), nn.Linear(32, 1, bias=False))

    def forward(self, x, c, y):
        e = self.embed(x)
        mask = c[:, None, :] == torch.arange(8)[None, :, None]
        e1 = torch.bmm(mask.float(), e) / 8
        e0 = e.sum(1, keepdim=True) / 8 - e1
        radius = x[:, None, :, 3].expand_as(mask)
        a = radius.masked_fill(~mask, 1.0).amin(2, keepdim=True)
        b = radius.masked_fill(mask, 1.0).amin(2, keepdim=True)
        s = self.head(torch.cat((e1, e0, a, b), 2)).squeeze(2)
        return s.masked_fill(y < 0, -1.0e5)


def train():
    RESULTS.mkdir(exist_ok=True)
    torch.manual_seed(591)
    rng = np.random.default_rng(8201)
    batch = sample(rng, slice(0, 48), 16384)
    y = batch[-1]
    keep = (y[:, 1] >= 0) & (y.max(1)[0] > 0)
    batch = [a[keep] for a in batch]
    val = sample(rng, slice(64, 80), 8192)
    model = Score()
    print(
        "Parameters",
        sum(p.numel() for p in model.parameters()),
        "eligible",
        len(batch[0]),
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
    best = -1
    for epoch in range(1, 13):
        for ids in torch.randperm(len(batch[0])).split(2048):
            x, c, t = [a[ids] for a in batch]
            s = model(x, c, t)
            loss = (s.logsumexp(1) - s.masked_fill(t <= 0, -1e5).logsumexp(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        with torch.no_grad():
            hit = np.concatenate(
                [matches(t, model(x, c, t)) for x, c, t in zip(*[a.split(2048) for a in val])]
            )
            print("epoch", epoch, "validation agreement", hit.mean(), flush=True)
            if hit.sum() > best:
                best = hit.sum()
                np.savez(
                    RESULTS / "pointset.npz",
                    **{k: v.numpy() for k, v in model.state_dict().items()},
                )


def infer(d, mask):
    model = Score()
    w = dict(np.load(RESULTS / "pointset.npz"))
    model.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
    idx = np.arange(mask.size, dtype="i4")
    with torch.no_grad():
        for rows in np.array_split(np.flatnonzero(~mask), 16):
            inp, keys = inputs(d, mask, rows)
            yy = torch.cat([model(*b).argmax(1) for b in zip(*[a.split(2048) for a in inp])])
            idx[rows] = keys[np.arange(len(rows)), yy.numpy()]
    return idx


def test(names):
    import pandas as pd

    rows = []
    folder = RESULTS / "mixed_b8_r0" / "pointset"
    folder.mkdir(parents=True, exist_ok=True)
    for k in names:
        d = data(k)
        mask = make(d["phase"].shape, 8, "mixed", offset(k, 8))
        idx = infer(d, mask)
        np.save(folder / f"{k}.npy", idx)
        E = edge(d)
        scores, _ = score(d, E, mask, idx, zone(E, mask.shape))
        rows.append(
            dict(
                name=k,
                den=8,
                kind="mixed",
                rep=0,
                method="pointset",
                sections=mask.any((1, 2)).sum(),
                **scores,
            )
        )
        print(k, scores["err"])
    pd.DataFrame(rows).to_csv(RESULTS / "pointset.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Specify train or one or more volume names")
    if sys.argv[1] == "train":
        train()
    else:
        test(sys.argv[1:])
