"""학습 루프와 평가: 모델마다 몇십 초 안에 끝나도록 작게."""
import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg

from .models import vae_loss, Schedule


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n - bs + 1, bs)]


def train_pixelcnn(model, x, epochs=8, bs=64, lr=2e-3, seed=0):
    rng = np.random.default_rng(seed)
    xb = torch.as_tensor((x > .5).astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, t0 = dict(loss=[]), time.time()
    for _ in range(epochs):
        tot = 0
        for b in _batches(len(xb), bs, rng):
            loss = F.binary_cross_entropy_with_logits(model(xb[b]), xb[b], reduction="sum") / len(b)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        hist["loss"].append(tot / len(xb))             # 그림 하나당 negative log-likelihood (nats)
    hist["seconds"] = time.time() - t0
    return hist


def train_autoencoder(model, x, epochs=15, bs=128, lr=2e-3, beta=1.0, seed=0):
    """AE면 재구성 손실만, VAE면 재구성 + β·KL."""
    rng = np.random.default_rng(seed)
    xt = torch.as_tensor(x)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, t0 = dict(loss=[], rec=[], kl=[]), time.time()
    is_vae = hasattr(model, "sample")
    for _ in range(epochs):
        s = np.zeros(3)
        for b in _batches(len(xt), bs, rng):
            if is_vae:
                logits, mu, lv = model(xt[b])
                loss, rec, kl = vae_loss(logits, xt[b], mu, lv, beta)
            else:
                logits, _ = model(xt[b])
                loss = rec = F.binary_cross_entropy_with_logits(logits, xt[b], reduction="sum") / len(b); kl = torch.zeros(())
            opt.zero_grad(); loss.backward(); opt.step()
            s += np.array([loss.item(), rec.item(), kl.item()]) * len(b)
        for k, v in zip(("loss", "rec", "kl"), s / len(xt)): hist[k].append(v)
    hist["seconds"] = time.time() - t0
    return hist


def train_gan(G, D, x, steps=3000, bs=64, lr=2e-4, snap_every=500, seed=0):
    """비포화 GAN 손실 (진짜는 1, 가짜는 0으로 판별기, 생성기는 가짜를 1로 속이기)."""
    rng = np.random.default_rng(seed)
    xt = torch.as_tensor(x)
    oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(.5, .999))
    oD = torch.optim.Adam(D.parameters(), lr=lr, betas=(.5, .999))
    z_fix = torch.randn(16, G.z, generator=torch.Generator().manual_seed(seed))
    hist, t0 = dict(d=[], g=[], d_real=[], d_fake=[], snaps={}), time.time()
    ones, zeros = torch.ones(bs, 1), torch.zeros(bs, 1)
    for s in range(1, steps + 1):
        real = xt[rng.integers(0, len(xt), bs)]
        fake = G(torch.randn(bs, G.z))
        dr, df = D(real), D(fake.detach())
        ld = F.binary_cross_entropy_with_logits(dr, ones) + F.binary_cross_entropy_with_logits(df, zeros)
        oD.zero_grad(); ld.backward(); oD.step()
        lg = F.binary_cross_entropy_with_logits(D(fake), ones)
        oG.zero_grad(); lg.backward(); oG.step()
        if s % 25 == 0:
            hist["d"].append(ld.item()); hist["g"].append(lg.item())
            hist["d_real"].append(torch.sigmoid(dr).mean().item()); hist["d_fake"].append(torch.sigmoid(df).mean().item())
        if s % snap_every == 0 or s == 50:
            G.eval()
            with torch.no_grad(): hist["snaps"][s] = G(z_fix).numpy()
            G.train()
    G.eval()
    hist["seconds"] = time.time() - t0
    return hist


def train_gan2d(G, D, x, steps=4000, bs=256, lr=1e-3, seed=0, snap=(200, 1000, 4000)):
    rng = np.random.default_rng(seed)
    xt = torch.as_tensor(x)
    oG, oD = torch.optim.Adam(G.parameters(), lr=lr, betas=(.5, .999)), torch.optim.Adam(D.parameters(), lr=lr, betas=(.5, .999))
    snaps = {}
    for s in range(1, steps + 1):
        real = xt[rng.integers(0, len(xt), bs)]
        fake = G(torch.randn(bs, 2))
        ld = F.binary_cross_entropy_with_logits(D(real), torch.ones(bs, 1)) + F.binary_cross_entropy_with_logits(D(fake.detach()), torch.zeros(bs, 1))
        oD.zero_grad(); ld.backward(); oD.step()
        lg = F.binary_cross_entropy_with_logits(D(fake), torch.ones(bs, 1))
        oG.zero_grad(); lg.backward(); oG.step()
        if s in snap:
            with torch.no_grad(): snaps[s] = G(torch.randn(1500, 2, generator=torch.Generator().manual_seed(1))).numpy()
    return snaps


def train_flow(flow, x, steps=3000, bs=256, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    xt = torch.as_tensor(x)
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist, t0 = dict(nll=[]), time.time()
    for s in range(steps):
        loss = -flow.log_prob(xt[rng.integers(0, len(xt), bs)]).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 25 == 0: hist["nll"].append(loss.item())
    hist["seconds"] = time.time() - t0
    return hist


def train_ddpm(model, x, sched, steps=4000, bs=128, lr=2e-3, y=None, p_uncond=.15, seed=0):
    """잡음을 섞은 x_t에서 섞은 잡음 ε을 맞히는 MSE. y가 있으면 15%는 조건을 지워 「조건 없음」도 함께 배움."""
    rng = np.random.default_rng(seed)
    xt = torch.as_tensor(x)
    yt = None if y is None else torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist, t0 = dict(loss=[]), time.time()
    run = 0
    for s in range(steps):
        b = rng.integers(0, len(xt), bs)
        x0 = xt[b]
        t = torch.randint(0, sched.T, (bs,))
        eps = torch.randn_like(x0)
        yb = None
        if yt is not None:
            yb = yt[b].clone()
            yb[torch.rand(bs) < p_uncond] = model.null
        loss = F.mse_loss(model(sched.q_sample(x0, t, eps), t, yb), eps)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        run = .98 * run + .02 * loss.item() if s else loss.item()
        if s % 25 == 0: hist["loss"].append(run)
    model.eval()
    hist["seconds"] = time.time() - t0
    return hist


def train_classifier(model, x, y, epochs=8, bs=128, lr=2e-3, seed=0):
    rng = np.random.default_rng(seed)
    xt, yt = torch.as_tensor(x), torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for b in _batches(len(xt), bs, rng):
            loss = F.cross_entropy(model(xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


# ---------------------------------------------------------------- 평가
@torch.no_grad()
def features(clf, x):
    clf.eval()
    return clf.features(torch.as_tensor(np.asarray(x, np.float32))).numpy()


def frechet_distance(f1, f2):
    """두 특징 집합을 Gaussian으로 보고 거리 (FID와 같은 식, 특징만 작은 분류기)."""
    m1, m2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2)
    cs = cs[0] if isinstance(cs, tuple) else cs
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


def precision_recall(f_real, f_fake, k=5):
    """k-최근접 반경으로: 가짜가 진짜 영역 안에 있나(정밀도) · 진짜가 가짜 영역에 덮이나(재현율)."""
    def radii(f):
        d = np.linalg.norm(f[:, None] - f[None], axis=-1)
        return np.sort(d, 1)[:, k]
    rr, rf = radii(f_real), radii(f_fake)
    d = np.linalg.norm(f_fake[:, None] - f_real[None], axis=-1)
    prec = float((d <= rr[None]).any(1).mean())
    rec = float((d.T <= rf[None]).any(1).mean())
    return prec, rec


@torch.no_grad()
def class_hist(clf, x):
    clf.eval()
    p = clf(torch.as_tensor(np.asarray(x, np.float32))).argmax(1).numpy()
    return np.bincount(p, minlength=4) / len(p), p
