"""자기 지도 학습 방법들 — 모두 라벨 없이 그림만으로 인코더를 학습."""
import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import augment, mask_patches
from .models import Encoder, Decoder, Projector, Predictor


def _loop(params, step, X, steps, bs, lr, seed):
    torch.manual_seed(seed); opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    hist, t0 = [], time.time()
    for i in range(steps):
        x = X[torch.randint(0, len(X), (bs,))]
        loss = step(x, i); opt.zero_grad(); loss.backward(); opt.step(); hist.append(float(loss.detach()))
    return dict(loss=hist, seconds=time.time() - t0)


def train_ae(X, steps=1500, bs=256, lr=2e-3, d=64, seed=0):
    torch.manual_seed(seed); enc, dec = Encoder(d), Decoder(d)
    h = _loop([*enc.parameters(), *dec.parameters()], lambda x, i: F.mse_loss(dec(enc(x)), x), X, steps, bs, lr, seed)
    return enc, h | dict(dec=dec)


def nt_xent(a, b, t=.2):
    z = F.normalize(torch.cat([a, b]), dim=1); s = z @ z.T / t; n = len(a)
    s.fill_diagonal_(-1e9); tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(n)])
    return F.cross_entropy(s, tgt)


def train_simclr(X, steps=1500, bs=256, lr=2e-3, d=64, t=.2, seed=0):
    torch.manual_seed(seed); enc, proj = Encoder(d), Projector(d)
    f = lambda x, i: nt_xent(proj(enc(augment(x))), proj(enc(augment(x))), t)   # noqa: E731
    return enc, _loop([*enc.parameters(), *proj.parameters()], f, X, steps, bs, lr, seed)


def train_simsiam(X, steps=1500, bs=256, lr=2e-3, d=64, stop_grad=True, seed=0):
    torch.manual_seed(seed); enc, proj, pred = Encoder(d), Projector(d), Predictor(64)

    def f(x, i):
        z1, z2 = proj(enc(augment(x))), proj(enc(augment(x))); p1, p2 = pred(z1), pred(z2)
        if stop_grad: z1, z2 = z1.detach(), z2.detach()
        return -(F.cosine_similarity(p1, z2).mean() + F.cosine_similarity(p2, z1).mean()) / 2
    return enc, _loop([*enc.parameters(), *proj.parameters(), *pred.parameters()], f, X, steps, bs, lr, seed)


def vicreg_loss(a, b, lam=25., mu=25., nu=1.):
    inv = F.mse_loss(a, b)
    std = lambda z: F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()          # noqa: E731
    def cov(z):
        z = z - z.mean(0); c = z.T @ z / (len(z) - 1); return (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]
    return lam * inv + mu * (std(a) + std(b)) + nu * (cov(a) + cov(b))


def train_vicreg(X, steps=1500, bs=256, lr=2e-3, d=64, seed=0):
    torch.manual_seed(seed); enc, proj = Encoder(d), Projector(d)
    f = lambda x, i: vicreg_loss(proj(enc(augment(x))), proj(enc(augment(x))))  # noqa: E731
    return enc, _loop([*enc.parameters(), *proj.parameters()], f, X, steps, bs, lr, seed)


def train_mae(X, steps=1500, bs=256, lr=2e-3, d=64, ratio=.6, seed=0):
    torch.manual_seed(seed); enc, dec = Encoder(d), Decoder(d)

    def f(x, i):
        xm, m = mask_patches(x, ratio); mm = m.view(-1, 1, 4, 4).float().repeat_interleave(4, 2).repeat_interleave(4, 3)
        return (((dec(enc(xm)) - x) ** 2) * mm).sum() / mm.sum()
    h = _loop([*enc.parameters(), *dec.parameters()], f, X, steps, bs, lr, seed)
    return enc, h | dict(dec=dec)


def train_jepa(X, steps=1500, bs=256, lr=2e-3, d=64, ratio=.6, ema=.996, patch=True, aug=0., seed=0):
    """가린 그림의 표현으로 가려진 조각들의 표현(EMA 목표 인코더)을 예측 — 픽셀을 복원하지 않음.
    patch=False면 조각이 아니라 그림 전체의 표현 하나만 예측 (붕괴하기 쉬움)."""
    torch.manual_seed(seed); enc = Encoder(d); tgt = copy.deepcopy(enc).requires_grad_(False)
    feat = lambda e, x: e.net[:6](x)                                     # noqa: E731  (B, 64, 4, 4) = 4×4 조각마다 64차원
    pred = nn.Sequential(nn.Conv2d(65, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 64, 1)) if patch else Predictor(d)

    def f(x, i):
        with torch.no_grad():
            for p, q in zip(tgt.parameters(), enc.parameters()): p.mul_(ema).add_(q.detach(), alpha=1 - ema)
        xm, m = mask_patches(augment(x, aug), ratio)
        if not patch:
            with torch.no_grad(): zt = F.layer_norm(tgt(x), (d,))
            return F.smooth_l1_loss(F.layer_norm(pred(enc(xm)), (d,)), zt)
        with torch.no_grad(): ft = F.layer_norm(feat(tgt, x).permute(0, 2, 3, 1), (64,))
        mm = m.view(-1, 1, 4, 4).float()
        fp = pred(torch.cat([feat(enc, xm), mm], 1)).permute(0, 2, 3, 1)
        w = m.view(-1, 4, 4, 1).float()
        return ((F.smooth_l1_loss(fp, ft, reduction="none") * w).sum() / (w.sum() * 64))
    ps = [*enc.parameters(), *pred.parameters()]
    return enc, _loop(ps, f, X, steps, bs, lr, seed)


@torch.no_grad()
def embed(enc, X, bs=1024, backbone=True):
    """backbone=True: 마지막 선형층 앞(4×4 조각 × 64 = 1024차원)을 표현으로 씀 — 방법마다 같은 자리."""
    f = enc.net[:-1] if backbone and hasattr(enc, "net") else enc
    enc.eval(); Z = torch.cat([f(X[i:i + bs]) for i in range(0, len(X), bs)]); enc.train(); return Z


def linear_probe(Ztr, ytr, Zte, yte, epochs=300, lr=1e-2, wd=1e-3):
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6; a, b = (Ztr - mu) / sd, (Zte - mu) / sd
    lin = nn.Linear(a.shape[1], int(ytr.max()) + 1); opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(lin(a), ytr).backward(); opt.step()
    with torch.no_grad(): return float((lin(b).argmax(1) == yte).float().mean())


def knn_acc(Ztr, ytr, Zte, yte, k=10):
    a, b = F.normalize(Ztr, dim=1), F.normalize(Zte, dim=1); idx = (b @ a.T).topk(k, 1).indices
    pred = torch.mode(ytr[idx], 1).values; return float((pred == yte).float().mean())


def eff_rank(Z):
    """유효 차원: 특이값 분포의 엔트로피 지수 (1 = 한 점으로 붕괴)."""
    s = torch.linalg.svdvals(Z - Z.mean(0)); p = s / s.sum(); return float(torch.exp(-(p * (p + 1e-12).log()).sum()))
