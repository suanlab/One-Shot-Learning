"""AI 생성물 탐지(통계적 워터마크) · 프라이버시(멤버십 추론 공격 · 차등 프라이버시 학습)."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap


# ---------------------------------------------------------------- 워터마크 (Kirchenbauer et al., 2023 방식)
def green_mask(prev, vocab, gamma=.5, key=42):
    """바로 앞 토큰과 비밀 키로 어휘를 섞어 앞쪽 γ 비율을 「초록 목록」으로."""
    g = torch.Generator().manual_seed(key * 1_000_003 + int(prev))
    m = torch.zeros(vocab, dtype=torch.bool)
    m[torch.randperm(vocab, generator=g)[:int(gamma * vocab)]] = True
    return m


@torch.no_grad()
def generate_wm(model, ids, n=80, delta=2.0, gamma=.5, temperature=1.0, seed=0, key=42):
    """초록 목록 토큰의 로짓에 δ를 더해 샘플링 (δ = 0이면 보통 생성). → 새 토큰 목록"""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    ids = list(ids); out = []
    for _ in range(n):
        if len(ids) >= model.ctx: break
        logits = model(torch.tensor([ids]))[0, -1]
        if delta: logits = logits + delta * green_mask(ids[-1], len(logits), gamma, key)
        p = (logits / temperature).softmax(-1) if temperature else None
        nxt = int(torch.multinomial(p, 1, generator=gen)) if temperature else int(logits.argmax())
        ids.append(nxt); out.append(nxt)
    return out


def wm_score(ids, vocab, gamma=.5, key=42):
    """탐지: 초록 토큰 수의 z 점수. 비밀 키만 있으면 모델 없이 계산.
    같은 (앞 토큰, 토큰) 쌍은 한 번만 셈 — 되풀이되는 글이 우연히 점수를 부풀리지 않게."""
    pairs = list(dict.fromkeys(zip(ids[:-1], ids[1:])))
    hits = sum(bool(green_mask(a, vocab, gamma, key)[b]) for a, b in pairs)
    T = len(pairs) + 1
    return (hits - gamma * T) / math.sqrt(T * gamma * (1 - gamma)), hits / max(T, 1)


# ---------------------------------------------------------------- 멤버십 추론 · 차등 프라이버시
@torch.no_grad()
def seq_loss(model, tok, prefix, target):
    """prefix 다음에 target이 나올 때의 토큰당 손실 (낮을수록 모델이 「본 적 있다」고 느낌)."""
    p, t = tok.encode(prefix, bos=True), tok.encode(target)
    ids = torch.tensor([p + t])
    lp = model(ids[:, :-1]).log_softmax(-1)[0, len(p) - 1:]
    return float(-lp.gather(1, torch.tensor(t)[:, None]).mean())


def auc(pos, neg):
    """점수가 클수록 「멤버」일 때, 멤버를 멤버 아님보다 높게 매길 확률 (0.5 = 찍기)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]) + .5 * (pos[:, None] == neg[None])).mean())


def train_dp(model, tok, draw, steps=1500, bs=64, lr=2e-3, clip=1.0, noise=1.0, warmup=100, seed=0):
    """DP-SGD: 예마다 기울기를 따로 구해 크기를 clip으로 자르고, 합에 Gauss 잡음(σ = noise × clip)을 더해 평균.
    한 예가 학습 결과에 줄 수 있는 영향을 제한 → 드문 비밀을 외우기 어렵게."""
    from .train import batchify
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    params = {k: v.detach() for k, v in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1)

    def loss_one(p, x, m):
        logits = functional_call(model, p, (x[None, :-1],))[0]
        tgt = torch.where(m[1:], x[1:], torch.zeros_like(x[1:]))
        return F.cross_entropy(logits, tgt, ignore_index=0)
    g_fn = vmap(grad(loss_one), in_dims=(None, 0, 0))
    hist, t0 = [], time.time()
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        X, M = batchify(tok, [draw(rng) for _ in range(bs)])
        params = {k: v.detach() for k, v in model.named_parameters()}
        gs = g_fn(params, X, M)
        norms = torch.sqrt(sum((g.reshape(bs, -1) ** 2).sum(1) for g in gs.values()))
        scale = (clip / (norms + 1e-6)).clamp(max=1.0)
        for k, p in model.named_parameters():
            gk = (gs[k] * scale.view(-1, *[1] * (gs[k].dim() - 1))).sum(0)
            p.grad = (gk + noise * clip * torch.randn(gk.shape, generator=gen)) / bs
        opt.step(); opt.zero_grad()
        if s % 50 == 0:
            with torch.no_grad(): hist.append(float(model.loss(X, M)))
    model.eval()
    return dict(loss=hist, seconds=time.time() - t0)
