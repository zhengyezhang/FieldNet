import argparse, itertools
import numpy as np
import torch
from data import load, patches, TEST, OFFSETS, DEVS, HERE
from model import OctantNet
from richer import FieldNet

torch.set_num_threads(3)


def getnet(name, device):
    ckpt = torch.load(HERE / (name + ".pt"), map_location="cpu", weights_only=True)
    net = FieldNet() if ckpt["config"].get("rich") else OctantNet()
    net.load_state_dict(ckpt["weights"])
    return net.to(device).eval()


@torch.no_grad()
def infer(net, grid, dist, invalid, sp, device, views=1):
    order = list(itertools.permutations(range(3)))
    if views == 3:
        order = order[::2]
    outputs = []
    for i in range(0, len(grid), 2048):
        g, d, v = [torch.tensor(x[i : i + 2048], device=device) for x in (grid, dist, invalid)]
        s = torch.tensor(sp, dtype=torch.float32, device=device).expand(len(g), -1)
        logits = []
        for perm in order[:views]:
            z = net(g.permute(0, *(a + 1 for a in perm)), d, v, s[:, list(perm)])
            inv = np.argsort(perm)
            slots = [0] + [1 + 2 * k + j for k in inv for j in range(2)]
            logits.append(z[:, slots])
        outputs.append(torch.stack(logits).mean(0).cpu().numpy())
    return np.concatenate(outputs)


def decode(d, m, net, device, views=1):

    measured = {
        **d,
        "phase": np.where(m, d["phase"].astype("i1"), -1),
        "quat": np.where(m[..., None], d["quat"], 0.0),
    }
    sp = np.log(d["spacing"]) - np.log(d["spacing"]).mean()
    hidden = np.flatnonzero(~m)
    out = np.arange(m.size, dtype="i")
    results = []
    for rows in np.array_split(hidden, max(1, len(hidden) // 125000)):
        refs, grid, dist, _ = patches(measured, m, rows)
        out[rows] = refs[:, 0]
        keep = refs[:, 1] >= 0
        if not keep.any():
            continue
        refs = refs[keep]
        grid = grid[keep]
        rows = rows[keep]
        invalid = (measured["phase"].ravel()[refs] == 0) & (refs >= 0)
        if isinstance(net, FieldNet):
            invalid = measured["phase"].ravel()[refs]
        z = infer(net, grid, dist[keep], invalid, sp, device, views)
        out[rows] = refs[np.arange(len(rows)), z[:, 0].argmax(1)]
        results.append((rows, refs, z))
    assert m.ravel()[out].all()
    return out, tuple(np.concatenate(x) for x in zip(*results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--views", type=int, default=1)
    p.add_argument("--split", default="test")
    p.add_argument("--out")
    p.add_argument("--device", default="cpu")
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--save", action="store_true")
    p.add_argument("--adapt", type=int, default=0)
    p.add_argument("--void-weight", type=float, default=1.0)
    a = p.parse_args()
    net = getnet(a.name, a.device)
    folder = HERE / (a.out or (a.name + "_" + a.split))
    folder.mkdir(exist_ok=True)
    for k in a.cases or (DEVS if a.split == "val" else TEST + OFFSETS):
        d, m = load(k, a.split, a.rep)
        if a.adapt:
            from adapt import adapt

            net = adapt(getnet(a.name, a.device), d, m, a.adapt, void_weight=a.void_weight)
        out, (rows, refs, z) = decode(d, m, net, a.device, a.views)
        np.save(folder / (k + ".npy"), out)
        if a.save:
            np.savez(folder / (k + ".npz"), rows=rows, refs=refs, z=z)
        print(k, len(rows), flush=True)
