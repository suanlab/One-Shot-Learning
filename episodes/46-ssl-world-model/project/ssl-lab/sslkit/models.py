import torch
import torch.nn as nn


class Encoder(nn.Module):
    """16×16 → d차원 표현 (작은 CNN)."""
    def __init__(self, d=64, c=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, 1, 1), nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, d))
        self.d = d

    def forward(self, x): return self.net(x)


class Decoder(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.fc = nn.Linear(d, 64 * 16)
        self.net = nn.Sequential(nn.GELU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GELU(), nn.ConvTranspose2d(32, 1, 4, 2, 1))

    def forward(self, z): return self.net(self.fc(z).view(-1, 64, 4, 4))


def Projector(d=64, h=128, o=64): return nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, o))


def Predictor(d=64, h=128): return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, d))


class Dynamics(nn.Module):
    """잠재 동역학: (z, a) → 다음 z (잔차로)."""
    def __init__(self, d=16, a=2, h=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d + a, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d))

    def forward(self, z, a): return z + self.net(torch.cat([z, a], -1))
