"""신경 연산자: 푸리에 신경 연산자(FNO) 1차원 · 비교용 CNN."""
import torch
import torch.nn as nn


class SpectralConv(nn.Module):
    """낮은 주파수 modes개만 학습한 복소 가중치로 곱함 → 격자 해상도와 무관."""
    def __init__(self, c, modes):
        super().__init__(); self.modes = modes
        self.w = nn.Parameter(torch.randn(c, c, modes, dtype=torch.cfloat) / (c * c))

    def forward(self, x):                                              # x (B, c, n)
        xh = torch.fft.rfft(x); out = torch.zeros_like(xh); m = min(self.modes, xh.shape[-1])
        out[..., :m] = torch.einsum("bim,iom->bom", xh[..., :m], self.w[..., :m])
        return torch.fft.irfft(out, n=x.shape[-1])


class FNO(nn.Module):
    def __init__(self, c=32, modes=12, layers=4):
        super().__init__(); self.lift = nn.Conv1d(2, c, 1)
        self.spec = nn.ModuleList([SpectralConv(c, modes) for _ in range(layers)]); self.loc = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers)])
        self.proj = nn.Sequential(nn.Conv1d(c, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))

    def forward(self, u):                                              # u (B, n) · 좌표를 함께 넣음
        n = u.shape[-1]; x = torch.linspace(0, 1, n).expand(len(u), n)
        h = self.lift(torch.stack([u, x], 1))
        for s, l in zip(self.spec, self.loc): h = torch.nn.functional.gelu(s(h) + l(h))
        return self.proj(h)[:, 0]


class CNN(nn.Module):
    """같은 깊이의 보통 1차원 CNN (커널 5 · 주기 패딩)."""
    def __init__(self, c=32, layers=4, k=5):
        super().__init__(); self.lift = nn.Conv1d(1, c, 1)
        self.convs = nn.ModuleList([nn.Conv1d(c, c, k, padding=k // 2, padding_mode="circular") for _ in range(layers)])
        self.proj = nn.Sequential(nn.Conv1d(c, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))

    def forward(self, u):
        h = self.lift(u[:, None])
        for cv in self.convs: h = torch.nn.functional.gelu(cv(h))
        return self.proj(h)[:, 0]


def rel_err(pred, true):
    return float(((pred - true).norm(dim=-1) / true.norm(dim=-1)).mean())


def fit(model, U0, UT, steps=1500, bs=32, lr=1e-3, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(model.parameters(), lr); g = torch.Generator().manual_seed(seed); hist = []
    for s in range(1, steps + 1):
        i = torch.randint(len(U0), (bs,), generator=g); loss = torch.nn.functional.mse_loss(model(U0[i]), UT[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 50 == 0: hist.append((s, loss.item()))
    return hist
