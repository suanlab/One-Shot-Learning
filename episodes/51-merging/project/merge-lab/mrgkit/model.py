"""공유 몸통(MLP) + 과제별 머리."""
import torch.nn as nn

from .data import D_IN, D_FEAT, N_CLS


class Trunk(nn.Module):
    def __init__(self, d=128, depth=3):
        super().__init__(); layers, k = [], D_IN
        for _ in range(depth): layers += [nn.Linear(k, d), nn.GELU()]; k = d
        self.net = nn.Sequential(*layers); self.d = d

    def forward(self, x):
        return self.net(x)


def head(d=128, out=N_CLS):
    return nn.Linear(d, out)


def pre_head(d=128):
    return nn.Linear(d, D_FEAT // 2)
