"""문맥 내 학습의 원리 실험: 어텐션만 있는 작은 트랜스포머와 「반복되는 무작위 토큰」 데이터로 귀납 헤드(induction head) 관찰."""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class AttnOnly(nn.Module):
    """MLP 없이 어텐션 층만 쌓은 트랜스포머 (층마다 사전 정규화 + 잔차). forward(…, keep=True)면 층마다 어텐션 가중치 저장."""
    def __init__(self, vocab, d=64, layers=2, heads=4, ctx=64):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.qkv = nn.ModuleList([nn.Linear(d, 3 * d) for _ in range(layers)])
        self.o = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, vocab))
        self.register_buffer("mask", torch.tril(torch.ones(ctx, ctx, dtype=torch.bool)), persistent=False)
        self.att = [None] * layers

    def forward(self, ids, keep=False):
        B, T = ids.shape
        x = self.tok(ids) + self.pos(torch.arange(T))
        for i, (ln, qkv, o) in enumerate(zip(self.ln, self.qkv, self.o)):
            q, k, v = qkv(ln(x)).split(x.shape[-1], -1)
            q, k, v = [t.view(B, T, self.h, self.dk).transpose(1, 2) for t in (q, k, v)]
            a = ((q @ k.transpose(-1, -2)) / math.sqrt(self.dk)).masked_fill(~self.mask[:T, :T], float("-inf")).softmax(-1)
            if keep: self.att[i] = a.detach()
            x = x + o((a @ v).transpose(1, 2).reshape(B, T, -1))
        return self.out(x)


def repeat_batch(rng, bs, vocab=32, T=80, L=16, max_gap=32, repeat=True):
    """무작위 토큰 열에 길이 L 조각을 무작위 위치 · 무작위 간격으로 한 번 더 넣음. → (토큰, 원본 시작, 복사 시작)"""
    x = rng.integers(0, vocab, (bs, T)); src = np.zeros(bs, int); dst = np.zeros(bs, int)
    for b in range(bs):
        g = rng.integers(0, max_gap + 1); i = rng.integers(0, T - 2 * L - g + 1); j = i + L + g
        if repeat: x[b, j:j + L] = x[b, i:i + L]
        src[b], dst[b] = i, j
    return torch.tensor(x), src, dst


@torch.no_grad()
def induction_stats(model, x, src, dst, L):
    """복사 구간의 다음 토큰 손실, 나머지 구간 손실, 층 · 헤드마다 귀납 점수(복사 위치 t가 원본의 「다음」 위치를 보는 어텐션 비율)
    와 이전 토큰 점수(바로 앞 위치를 보는 비율)."""
    model.eval()
    lg = model(x[:, :-1], keep=True)
    loss = F.cross_entropy(lg.transpose(1, 2), x[:, 1:], reduction="none")
    cp = torch.zeros_like(loss, dtype=torch.bool)
    for b in range(len(x)): cp[b, dst[b]:dst[b] + L - 1] = True
    bi, kk = torch.arange(len(x))[:, None], torch.arange(L - 1)[None]
    qi, ki = torch.tensor(dst)[:, None] + kk, torch.tensor(src)[:, None] + kk + 1
    ind = [a.permute(0, 2, 3, 1)[bi, qi, ki].mean((0, 1)).numpy() for a in model.att]      # 층마다 (헤드,)
    T = x.shape[1] - 1; t = torch.arange(1, T)
    prev = [a[:, :, t, t - 1].mean((0, 2)).numpy() for a in model.att]
    model.train()
    return dict(copy=loss[cp].mean().item(), other=loss[~cp].mean().item(), induction=ind, prev=prev)
