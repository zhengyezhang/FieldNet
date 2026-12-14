import random, argparse
import numpy as np
import torch
from model import OctantNet
from richer import FieldNet
from data import HERE, load
from itertools import permutations

torch.set_num_threads(3)


def fetch(split, device, rich=False):
    packs = []
    for path in sorted((HERE / "training").glob(split + "_*.npz")):
        with np.load(path) as f:
            a = [f[k] for k in ["grid", "dist", "phase" if rich else "invalid", "label"]]
            if split == "val":
                a = [v[::4] for v in a]
            spacing = load(path.stem.split("_")[1], split)[0]["spacing"]
            shape = np.log(spacing) - np.log(spacing).mean()
            packs.append((*a, np.tile(shape.astype("f"), (len(a[0]), 1))))
    return tuple(torch.tensor(np.concatenate(a), device=device) for a in zip(*packs))


def obj(scores, labels, aux):

    valid = labels.any(-1)
    ce = scores.logsumexp(-1) - scores.masked_fill(labels == 0, -100.0).logsumexp(-1)
    ce = ce * valid
    return ce[:, 0].mean() + aux * ce[:, 1:].mean()


def validate(net, data):
    losses = []
    hits = []
    with torch.no_grad():
        g, d, i, y, s = data
        for a in range(0, len(g), 1024):
            f = slice(a, a + 1024)
            z = net(g[f], d[f], i[f], s[f])
            losses.append(obj(z, y[f], 0))
            hits.append(y[f, 0].gather(1, z[:, 0].argmax(-1, keepdim=True)))
    return torch.stack(losses).mean().item(), torch.cat(hits).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--aux", type=float, default=0.65)
    p.add_argument("--name", default="oct17")
    p.add_argument("--device", default="cpu")
    p.add_argument("--rich", action="store_true")
    args = p.parse_args()
    device = args.device
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    net = (FieldNet() if args.rich else OctantNet()).to(device)
    print(sum(t.numel() for t in net.parameters()), flush=True)
    train = fetch("train", device, args.rich)
    dev = fetch("val", device, args.rich)
    print("samples", len(train[0]), len(dev[0]), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.005)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=1, steps_per_epoch=args.steps, pct_start=0.08
    )
    best = float("inf")
    for step in range(1, args.steps + 1):
        v = torch.randint(len(train[0]), (args.batch,), device=device)
        g, d, i, y, s = [a.index_select(0, v) for a in train]
        order = random.choice(list(permutations(range(3))))
        g = g.permute(0, *(1 + k for k in order))
        y = y[:, [0] + [1 + 2 * k + t for k in order for t in range(2)]]
        logits = net(g, d, i, s[:, list(order)])
        loss = obj(logits, y, args.aux)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if step in [10, 100] or step % 250 == 0 or step == args.steps:
            nll, acc = validate(net, dev)
            print(step, round(loss.item(), 6), round(nll, 6), round(acc, 6), flush=True)
            if nll < best:
                best = nll
                torch.save(
                    dict(
                        weights=net.state_dict(),
                        step=step,
                        config={k: v for k, v in vars(args).items() if k != "device"},
                    ),
                    HERE / (args.name + ".pt"),
                )


if __name__ == "__main__":
    main()
