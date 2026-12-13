"""물리 정보 신경망(PINN): 감쇠 진동 x'' + 2ζω x' + ω² x = 0 을 데이터 없이 방정식으로 풀기."""
import math
import torch
import torch.nn as nn


def exact(t, zeta=0.15, omega=4.0):
    wd = omega * math.sqrt(1 - zeta ** 2)
    return torch.exp(-zeta * omega * t) * (torch.cos(wd * t) + zeta * omega / wd * torch.sin(wd * t))


class Net(nn.Module):
    def __init__(self, d=64):
        super().__init__(); self.net = nn.Sequential(nn.Linear(1, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, t):
        return self.net(t[:, None])[:, 0]


def residual(m, t, zeta=0.15, omega=4.0):
    t = t.clone().requires_grad_(True); x = m(t)
    dx = torch.autograd.grad(x.sum(), t, create_graph=True)[0]; ddx = torch.autograd.grad(dx.sum(), t, create_graph=True)[0]
    return ddx + 2 * zeta * omega * dx + omega ** 2 * x


def train_pinn(m, T=3.0, steps=3000, n_col=200, lr=2e-3, w_ic=10.0, data=None, seed=0, log=100):
    """data: (t, x) 관측이 있으면 함께 맞춤. 초기 조건 x(0) = 1, x'(0) = 0."""
    torch.manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr=lr); hist = []
    t0 = torch.zeros(1)
    for s in range(1, steps + 1):
        tc = torch.rand(n_col) * T; L_pde = residual(m, tc).pow(2).mean()
        tt = t0.clone().requires_grad_(True); x0 = m(tt); dx0 = torch.autograd.grad(x0.sum(), tt, create_graph=True)[0]
        L_ic = (x0 - 1).pow(2).mean() + dx0.pow(2).mean(); L = L_pde + w_ic * L_ic
        if data is not None: L = L + 10 * (m(data[0]) - data[1]).pow(2).mean()
        opt.zero_grad(); L.backward(); opt.step()
        if s % log == 0 or s == 1: hist.append((s, L_pde.item(), L_ic.item()))
    return hist
