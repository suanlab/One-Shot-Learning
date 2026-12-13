"""에너지 예측 모델: 좌표를 그대로 넣는 MLP vs 거리만 쓰는 불변 모델."""
import torch
import torch.nn as nn


class CoordMLP(nn.Module):
    """좌표 N×2를 펼쳐 넣음 → 회전 · 순서 바꾸기에 불변이 아님."""
    def __init__(self, N=5, d=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(2 * N, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))

    def forward(self, pos):
        return self.net(pos.flatten(1))[:, 0]


class PairNet(nn.Module):
    """짝마다 거리 r을 RBF로 펴서 작은 MLP → 모든 짝을 더함. 회전 · 이동 · 순서에 불변 (SchNet의 아주 작은 판)."""
    def __init__(self, d=64, n_rbf=32, cutoff=5.0):
        super().__init__(); self.register_buffer("mu", torch.linspace(0, cutoff, n_rbf)); self.gamma = (n_rbf / cutoff) ** 2
        self.net = nn.Sequential(nn.Linear(n_rbf, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))

    def forward(self, pos):
        N = pos.shape[1]; i, j = torch.triu_indices(N, N, 1)
        r = (pos[:, i] - pos[:, j]).norm(dim=-1)                       # (B, 짝 수)
        rbf = torch.exp(-self.gamma * (r[..., None] - self.mu) ** 2)
        return self.net(rbf)[..., 0].sum(1)


def predict_forces(model, pos):
    p = pos.clone().requires_grad_(True); E = model(p).sum()
    return -torch.autograd.grad(E, p)[0]


def fit_energy(model, X, E, steps=3000, bs=128, lr=1e-3, augment=False, seed=0):
    """에너지 회귀 (표준화한 MSE). augment=True면 배치마다 무작위 회전."""
    from .particles import random_rotate
    torch.manual_seed(seed); opt = torch.optim.Adam(model.parameters(), lr); mu, sd = E.mean(), E.std(); g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(len(X), (bs,), generator=g); x = random_rotate(X[i], seed=seed * 100000 + s) if augment else X[i]
        loss = torch.nn.functional.mse_loss((model(x) - mu) / sd, (E[i] - mu) / sd); opt.zero_grad(); loss.backward(); opt.step()
    return model
