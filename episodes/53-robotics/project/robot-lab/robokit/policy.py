"""정책: 행동 복제 MLP(평균 제곱 오차) · 확산 정책(행동 덩어리를 잡음에서 복원)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i, o, d=256, depth=3):
    layers, k = [], i
    for _ in range(depth): layers += [nn.Linear(k, d), nn.SiLU()]; k = d
    return nn.Sequential(*layers, nn.Linear(k, o))


class BC(nn.Module):
    """관측 → 행동 덩어리 H×2 (H=1이면 한 걸음)."""
    def __init__(self, obs_dim=4, H=1):
        super().__init__(); self.H = H; self.net = mlp(obs_dim, 2 * H)

    def forward(self, o):
        return self.net(o).view(len(o), self.H, 2)

    def act(self, o, t=0):
        with torch.no_grad(): a = self(o)
        return a[:, 0] if self.H == 1 else a


def fit_bc(pi, O, A, steps=3000, bs=256, lr=1e-3, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(pi.parameters(), lr); A = A.view(len(A), pi.H, 2); g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(len(O), (bs,), generator=g); loss = F.mse_loss(pi(O[i]), A[i]) / 0.01
        opt.zero_grad(); loss.backward(); opt.step()
    return pi


class Diffusion(nn.Module):
    """확산 정책: 관측을 조건으로 행동 덩어리(H×2)의 잡음을 예측하는 MLP. DDPM으로 학습, DDIM으로 빠르게 샘플링."""
    def __init__(self, obs_dim=4, H=8, K=50):
        super().__init__(); self.H, self.K = H, K
        k = torch.arange(1, K + 1) / K; ab = torch.cos((k + 0.008) / 1.008 * math.pi / 2) ** 2 / math.cos(0.008 / 1.008 * math.pi / 2) ** 2
        self.register_buffer("ab", ab.clamp(1e-4, 0.9999))                 # 코사인 일정: 마지막에는 거의 순수한 잡음
        self.net = mlp(2 * H + obs_dim + 16, 2 * H); self.gen = torch.Generator().manual_seed(0)

    def temb(self, k):
        f = torch.exp(-math.log(1000) * torch.arange(8) / 8); x = k[:, None].float() * f
        return torch.cat([x.sin(), x.cos()], 1)

    def forward(self, a_noisy, o, k):
        return self.net(torch.cat([a_noisy.flatten(1), o, self.temb(k)], 1)).view(len(o), self.H, 2)

    def loss(self, o, a):
        k = torch.randint(0, self.K, (len(o),)); e = torch.randn_like(a); ab = self.ab[k][:, None, None]
        return F.mse_loss(self(ab.sqrt() * a + (1 - ab).sqrt() * e, o, k), e)

    @torch.no_grad()
    def sample(self, o, steps=10, seed=None, x0=None):
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        x = x0 if x0 is not None else torch.randn(len(o), self.H, 2, generator=g) if g is not None else torch.randn(len(o), self.H, 2)
        ks = torch.linspace(self.K - 1, 0, steps).long()
        for i, k in enumerate(ks):
            kk = torch.full((len(o),), int(k)); ab = self.ab[k]; e = self(x, o, kk)
            x0 = (x - (1 - ab).sqrt() * e) / ab.sqrt()
            ab_prev = self.ab[ks[i + 1]] if i + 1 < len(ks) else torch.tensor(1.0)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e              # DDIM (결정적)
        return x

    def act(self, o, t=0):
        """한 판 안에서는 같은 시작 잡음을 계속 써서, 다시 계획할 때 갈래가 바뀌지 않게 함."""
        if t == 0 or getattr(self, "noise", None) is None or len(self.noise) != len(o):
            self.noise = torch.randn(len(o), self.H, 2, generator=self.gen)
        return self.sample(o, x0=self.noise.clone()) / SCALE


SCALE = 10.0                                                            # 행동(최대 0.1)을 ±1 근처로 키워 학습


def fit_diffusion(pi, O, A, steps=4000, bs=256, lr=1e-3, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(pi.parameters(), lr); A = A.view(len(A), pi.H, 2) * SCALE; g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(len(O), (bs,), generator=g); loss = pi.loss(O[i], A[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return pi
