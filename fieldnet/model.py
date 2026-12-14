import torch
from torch import nn
import numpy as np
from itertools import product


class OctantNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        idx = np.arange(729).reshape(9, 9, 9)
        blocks = []
        for signs in product((-1, 1), repeat=3):
            blocks.append(idx[np.ix_(*[4 + np.arange(5) * s for s in signs])].ravel())
        self.register_buffer("index", torch.tensor(np.stack(blocks).ravel()))
        self.register_buffer("adj", torch.tensor([[a ^ 4, a ^ 2, a ^ 1, a ^ 7] for a in range(8)]))
        self.register_buffer("signs", torch.tensor(list(product((-1.0, 1.0), repeat=3))))
        r2 = torch.arange(5).float().square()
        self.register_buffer(
            "radius",
            (1 + r2[:, None, None] + r2[None, :, None] + r2[None, None, :])
            .rsqrt()
            .reshape(1, 1, 125)
            * 2,
        )

        self.encode = nn.Sequential(
            nn.Linear(3 * 125 + 4, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.merge = nn.Sequential(
            nn.Linear(width * 5, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.readout = nn.Sequential(nn.Linear(2 * width + 4, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(self, grid, dist, invalid, spacing):
        n = len(grid)
        raw = grid.flatten(1).index_select(1, self.index).reshape(n, 8, 125)
        group = torch.arange(1, 5, device=grid.device).reshape(1, 4, 1, 1)
        yes = torch.where(invalid[:, :, None, None], raw[:, None] == -1, raw[:, None] == group)
        evidence = (yes.float() * 2 - (raw != 0).float()[:, None]) * self.radius
        mask = (raw != 0).float() * self.radius
        void = (raw == -1).float() * self.radius
        meta = torch.cat(
            (
                dist[:, :, None] / 3,
                invalid.float()[:, :, None],
                spacing[:, None, :].expand(-1, 4, -1)[:, :, :2],
            ),
            dim=-1,
        )
        meta = meta.reshape(n * 4, 1, 4).expand(-1, 8, -1)
        common = torch.cat((mask, void), dim=-1)[:, None].expand(-1, 4, -1, -1)
        features = torch.cat((evidence, common), dim=-1).reshape(n * 4, 8, -1)
        h = self.encode(torch.cat([features, meta], dim=-1))
        nb = h.index_select(1, self.adj.flatten()).reshape(n * 4, 8, -1)
        h = self.merge(torch.cat((h, nb), dim=-1))
        logits = self.readout(torch.cat((h, h.mean(1, keepdim=True).expand_as(h), meta), dim=-1))
        centre = logits[:, :, 0].mean(1)

        axial = logits[:, :, 1:]
        odd = (axial * self.signs).mean(1)
        even = axial.mean(1)
        faces = torch.stack((even - odd, even + odd), dim=-1).flatten(1)
        scores = torch.cat((centre[:, None], faces), 1).reshape(n, 4, 7).transpose(1, 2)
        return scores.masked_fill(dist[:, None] == 0, -100.0)
