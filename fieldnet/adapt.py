import torch
import numpy as np
from data import patches
from richer import FieldNet


def adapt(net, d, m, steps=160, lr=0.00035, seed=482, void_weight=1.0):
    torch.manual_seed(seed)
    dev = next(net.parameters()).device

    obs = {
        **d,
        "phase": np.where(m, d["phase"].astype("i1"), -1),
        "quat": np.where(m[..., None], d["quat"], 0.0),
    }
    rows = np.flatnonzero(m)
    refs, g, r, y = patches(obs, m, rows, True)
    assert np.all(g[:, 4, 4, 4] == 0) and np.all(refs != rows[:, None])
    keep = (refs[:, 1] >= 0) & (y[:, 0].sum(-1) > 0)
    assert np.all(m.ravel()[refs[refs >= 0]])
    inv = (obs["phase"].ravel()[refs] == 0) & (refs >= 0)
    sp = np.log(d["spacing"]) - np.log(d["spacing"]).mean()
    s = torch.tensor(sp, device=dev, dtype=torch.float32).expand(512, -1)
    ph = obs["phase"].ravel()[refs]
    support = ph if isinstance(net, FieldNet) else inv
    train = [torch.tensor(v[keep], device=dev) for v in (g, r, support, y[:, :1], inv)]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    net.train()
    for j in range(steps):
        ids = torch.randint(len(train[0]), (512,), device=dev)
        g, r, support, y, inv = [t.index_select(0, ids) for t in train]
        z = net(g, r, support, s)[:, :1]
        ce = (z.logsumexp(-1) - z.masked_fill(y == 0, -100).logsumexp(-1))[:, 0]
        unindexed = (y[:, 0].bool() & inv).any(-1)
        loss = (ce * torch.where(unindexed, void_weight, 1.0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()
