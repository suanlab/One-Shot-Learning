"""두 가지 학습: 다음 토큰 예측(AR)과 마스크 확산(MDLM식 가중 교차 엔트로피)."""
import math
import time
import torch
import torch.nn.functional as F

from .data import MASK


def set_seed(s):
    torch.manual_seed(s)


def ar_loss(m, x, bos):
    """x 앞에 BOS를 붙여 다음 토큰을 맞힘."""
    inp = torch.cat([torch.full((len(x), 1), bos), x[:, :-1]], 1)
    return F.cross_entropy(m(inp).flatten(0, 1), x.flatten())


def corrupt(x, t):
    """앞 과정: 토큰마다 확률 t로 가림. t: (B,)"""
    msk = torch.rand(x.shape) < t[:, None]
    return torch.where(msk, torch.full_like(x, MASK), x), msk


def mdm_loss(m, x, eps=1e-3):
    """마스크 확산 손실: t ~ U(0,1), 가린 자리만 맞히고 1/t로 가중 (연속 시간 ELBO)."""
    t = torch.rand(len(x)) * (1 - eps) + eps
    xt, msk = corrupt(x, t)
    ce = F.cross_entropy(m(xt).flatten(0, 1), x.flatten(), reduction="none").view(x.shape)
    return ((ce * msk).sum(1) / t).mean() / x.shape[1]


def train(m, X, kind, steps=3000, bs=128, lr=1e-3, seed=0, bos=None, log=100):
    """kind: "ar" 또는 "mdm". 반환: dict(loss=[(step, loss)], seconds)"""
    set_seed(seed); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01); hist, t0, run = [], time.time(), None
    for s in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = lr * min(1, s / 100) * 0.5 * (1 + math.cos(math.pi * s / steps))
        x = X[torch.randint(len(X), (bs,))]
        loss = ar_loss(m, x, bos) if kind == "ar" else mdm_loss(m, x)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        run = loss.item() if run is None else .95 * run + .05 * loss.item()
        if s % log == 0 or s == 1: hist.append((s, run))
    return dict(loss=hist, seconds=time.time() - t0)
