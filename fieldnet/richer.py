import torch
from torch import nn
import numpy as np
from model import OctantNet


class FieldNet(OctantNet):
    def __init__(self, width=80):
        super().__init__(width)
        self.encode = nn.Sequential(
            nn.Linear(4 * 125 + 6, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.readout = nn.Sequential(nn.Linear(2 * width + 6, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(self, grid, dist, phase, spacing):
        n = len(grid)
        raw = grid.flatten(1).index_select(1, self.index).reshape(n, 8, 125)
        group = torch.arange(1, 5, device=grid.device).reshape(1, 4, 1, 1)
        invalid = phase == 0
        yes = torch.where(invalid[:, :, None, None], raw[:, None] == -1, raw[:, None] == group)
        mask = (raw != 0).float()
        evidence = (yes.float() * 2 - mask[:, None]) * self.radius

        ph = phase.gather(1, (raw.long().reshape(n, -1) - 1).clamp(0, 3)).reshape(n, 8, 125)
        other = (
            (ph[:, None] != phase[:, :, None, None]) & ((raw > 0) & (raw <= 4))[:, None]
        ).float()
        common = torch.stack([mask, (raw == -1).float()], dim=1) * self.radius
        common = common.permute(0, 2, 1, 3).flatten(2)[:, None].expand(-1, 4, -1, -1)
        features = torch.cat([evidence, other * self.radius, common], -1).reshape(n * 4, 8, -1)
        meta = torch.cat(
            (
                dist[:, :, None] / 3,
                invalid.float()[:, :, None],
                other.mean((2, 3))[:, :, None] * 10,
                spacing[:, None, :].expand(-1, 4, -1),
            ),
            dim=-1,
        )
        meta = meta.reshape(n * 4, 1, 6).expand(-1, 8, -1)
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
