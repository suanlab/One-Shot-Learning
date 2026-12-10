"""PyTorch만으로 만든 작은 생성 모델: PixelCNN · AE/VAE · GAN · RealNVP · DDPM(조건부 · 가이던스) · 평가용 분류기."""
import math

import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 자기회귀: PixelCNN
class MaskedConv(nn.Conv2d):
    """자기보다 위 · 왼쪽 픽셀만 보도록 커널을 가림 (A: 자기 자신도 가림, B: 자기 자신은 봄)."""
    def __init__(self, kind, *a, **kw):
        super().__init__(*a, **kw)
        k = self.kernel_size[0]
        m = torch.ones_like(self.weight)
        m[:, :, k // 2, k // 2 + (kind == "B"):] = 0
        m[:, :, k // 2 + 1:] = 0
        self.register_buffer("mask", m)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)


class PixelCNN(nn.Module):
    def __init__(self, ch=48, layers=6):
        super().__init__()
        mods = [MaskedConv("A", 1, ch, 7, padding=3), nn.ReLU()]
        for _ in range(layers - 1):
            mods += [MaskedConv("B", ch, ch, 3, padding=1), nn.ReLU()]
        mods += [nn.Conv2d(ch, 1, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)                            # 픽셀마다 「켜질」 로짓

    @torch.no_grad()
    def sample(self, n, size=16):
        x = torch.zeros(n, 1, size, size)
        for i in range(size):
            for j in range(size):
                p = torch.sigmoid(self(x)[:, 0, i, j])
                x[:, 0, i, j] = torch.bernoulli(p)
        return x


# ---------------------------------------------------------------- 오토인코더 · VAE
class Encoder(nn.Module):
    def __init__(self, z=2, out_mult=1):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(64 * 16, 128), nn.ReLU(), nn.Linear(128, z * out_mult))

    def forward(self, x):
        return self.fc(self.conv(x))


class Decoder(nn.Module):
    def __init__(self, z=2):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(z, 128), nn.ReLU(), nn.Linear(128, 64 * 16), nn.ReLU())
        self.deconv = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1))

    def forward(self, z):
        return self.deconv(self.fc(z).view(-1, 64, 4, 4))    # 로짓


class AE(nn.Module):
    def __init__(self, z=2):
        super().__init__()
        self.enc, self.dec, self.z = Encoder(z), Decoder(z), z

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


class VAE(nn.Module):
    def __init__(self, z=2):
        super().__init__()
        self.enc, self.dec, self.z = Encoder(z, 2), Decoder(z), z

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, 1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()     # 재매개변수화
        return self.dec(z), mu, logvar

    @torch.no_grad()
    def sample(self, n):
        return torch.sigmoid(self.dec(torch.randn(n, self.z)))


def vae_loss(logits, x, mu, logvar, beta=1.0):
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp()) / len(x)
    return rec + beta * kl, rec, kl


# ---------------------------------------------------------------- GAN
class Generator(nn.Module):
    def __init__(self, z=16):
        super().__init__()
        self.z = z
        self.fc = nn.Sequential(nn.Linear(z, 64 * 16), nn.BatchNorm1d(64 * 16), nn.ReLU())
        self.net = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                                 nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid())

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 64, 4, 4))

    @torch.no_grad()
    def sample(self, n):
        self.eval()
        return self(torch.randn(n, self.z))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(.2), nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(.2),
                                 nn.Flatten(), nn.Linear(64 * 16, 1))

    def forward(self, x):
        return self.net(x)                             # 진짜일 로짓


def mlp(d_in, d_out, h=128, layers=3):
    mods, d = [], d_in
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.SiLU()]; d = h
    return nn.Sequential(*mods, nn.Linear(d, d_out))


# ---------------------------------------------------------------- 정규화 흐름: RealNVP (2차원)
class Coupling(nn.Module):
    """한쪽 좌표는 그대로, 다른 쪽은 그쪽을 보고 늘이고(s) 옮김(t). 역변환과 야코비안이 쉬움."""
    def __init__(self, flip):
        super().__init__()
        self.flip = flip
        self.st = mlp(1, 2, 64)

    def forward(self, x):                              # 데이터 → 잡음 방향
        a, b = (x[:, 1:], x[:, :1]) if self.flip else (x[:, :1], x[:, 1:])
        s, t = self.st(a).chunk(2, 1)
        s = torch.tanh(s)
        b = b * s.exp() + t
        out = torch.cat([b, a], 1) if self.flip else torch.cat([a, b], 1)
        return out, s.sum(1)

    def inverse(self, y):
        a, b = (y[:, 1:], y[:, :1]) if self.flip else (y[:, :1], y[:, 1:])
        s, t = self.st(a).chunk(2, 1)
        s = torch.tanh(s)
        b = (b - t) * (-s).exp()
        return torch.cat([b, a], 1) if self.flip else torch.cat([a, b], 1)


class RealNVP(nn.Module):
    def __init__(self, n=8):
        super().__init__()
        self.layers = nn.ModuleList(Coupling(i % 2 == 1) for i in range(n))

    def forward(self, x):
        logdet = torch.zeros(len(x))
        for l in self.layers:
            x, ld = l(x); logdet = logdet + ld
        return x, logdet

    def log_prob(self, x):
        z, logdet = self(x)
        return -0.5 * (z ** 2).sum(1) - math.log(2 * math.pi) + logdet

    @torch.no_grad()
    def sample(self, n, return_steps=False):
        x = torch.randn(n, 2)
        steps = [x]
        for l in reversed(self.layers):
            x = l.inverse(x); steps.append(x)
        return steps if return_steps else x


# ---------------------------------------------------------------- 확산 모델: DDPM
def time_embed(t, dim=32):
    half = dim // 2
    f = torch.exp(-math.log(1000) * torch.arange(half) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Schedule:
    def __init__(self, T=100, b0=1e-4, b1=.04):
        self.T = T
        self.beta = torch.linspace(b0, b1, T)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, 0)

    def q_sample(self, x0, t, eps):
        ab = self.abar[t].view(-1, *[1] * (x0.dim() - 1))
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


class Denoiser2D(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = mlp(2 + 32, 2, h, 4)

    def forward(self, x, t, y=None):
        return self.net(torch.cat([x, time_embed(t)], 1))


class ResBlock(nn.Module):
    def __init__(self, ch, emb):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(ch, ch, 3, padding=1), nn.Conv2d(ch, ch, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, ch), nn.GroupNorm(8, ch)
        self.e = nn.Linear(emb, ch)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))) + self.e(e)[:, :, None, None]
        return x + self.c2(F.silu(self.n2(h)))


class TinyUNet(nn.Module):
    """16 × 16 → 8 × 8 → 16 × 16, 시간과 (선택) 부류를 더해 넣는 작은 U-Net. 잡음 ε을 예측."""
    def __init__(self, ch=32, n_classes=4):
        super().__init__()
        emb = 64
        self.t_mlp = nn.Sequential(nn.Linear(32, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.c_emb = nn.Embedding(n_classes + 1, emb)      # 마지막 = 「조건 없음」
        self.null = n_classes
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        self.d1 = ResBlock(ch, emb)
        self.down = nn.Conv2d(ch, ch * 2, 4, 2, 1)
        self.m1 = ResBlock(ch * 2, emb)
        self.up = nn.ConvTranspose2d(ch * 2, ch, 4, 2, 1)
        self.u1 = ResBlock(ch, emb)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x, t, y=None):
        if y is None:
            y = torch.full((len(x),), self.null, dtype=torch.long)
        e = self.t_mlp(time_embed(t)) + self.c_emb(y)
        h1 = self.d1(self.inp(x), e)
        h = self.m1(self.down(h1), e)
        h = self.u1(self.up(h) + h1, e)
        return self.out(h)


@torch.no_grad()
def ddpm_sample(model, sched, shape, y=None, guidance=0.0, return_steps=(), seed=None, clip=1.0):
    """잡음에서 시작해 T단계 거꾸로. guidance > 0이면 분류기 없는 가이던스: ε = ε_uncond + w (ε_cond − ε_uncond)."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    model.eval()
    x = torch.randn(shape, generator=g)
    steps = {}
    for t in reversed(range(sched.T)):
        tt = torch.full((shape[0],), t, dtype=torch.long)
        eps = model(x, tt, y)
        if guidance and y is not None:
            eps_u = model(x, tt, None)
            eps = eps_u + (1 + guidance) * (eps - eps_u)
        a, ab, b = sched.alpha[t], sched.abar[t], sched.beta[t]
        ab_prev = sched.abar[t - 1] if t > 0 else torch.tensor(1.0)
        x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()                       # 깨끗한 데이터의 추정
        if clip: x0 = x0.clamp(-clip, clip)                                # 그림은 범위 안으로
        x = ab_prev.sqrt() * b / (1 - ab) * x0 + a.sqrt() * (1 - ab_prev) / (1 - ab) * x
        if t > 0:
            x = x + (b * (1 - ab_prev) / (1 - ab)).sqrt() * torch.randn(shape, generator=g)
        if t in return_steps:
            steps[t] = x.clone()
    return (x, steps) if return_steps else x


# ---------------------------------------------------------------- 평가용 분류기 (특징 추출)
class ShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                                      nn.Linear(64 * 16, 64), nn.ReLU())
        self.head = nn.Linear(64, 4)

    def forward(self, x):
        return self.head(self.features(x))
