"""PyTorch만으로 만든 작은 GPT (읽는 모델): 토큰 · 위치 임베딩 → (마스크 셀프 어텐션 + MLP) × 층 → 다음 토큰 확률. KV 캐시 지원."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d, heads, ctx):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.register_buffer("mask", torch.tril(torch.ones(ctx, ctx, dtype=torch.bool)), persistent=False)
        self.last_att = None

    def forward(self, x, cache=None, keep=False):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, -1)
        q, k, v = [t.view(B, T, self.h, self.dk).transpose(1, 2) for t in (q, k, v)]   # (B, h, T, dk)
        if cache is not None:                                    # KV 캐시: 앞에서 계산한 k · v를 이어 붙임
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)                 # (B, h, T, S)
        att = att.masked_fill(~self.mask[S - T:S, :S], float("-inf")).softmax(-1)
        if keep: self.last_att = att.detach()
        return self.out((att @ v).transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, heads, ctx):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads, ctx)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cache=None, keep=False):
        x = x + self.att(self.ln1(x), cache, keep)               # 사전 정규화 + 잔차
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d=128, layers=4, heads=4, ctx=96):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads, ctx) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight                       # 입력 · 출력 임베딩 공유
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, .02)
            if getattr(m, "bias", None) is not None: nn.init.zeros_(m.bias)

    def forward(self, ids, caches=None, start=0, keep=False):
        T = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(start, start + T))
        for i, b in enumerate(self.blocks):
            x = b(x, None if caches is None else caches[i], keep)
        return self.head(self.ln(x))

    def loss(self, ids, mask=None):
        """다음 토큰 예측의 교차 엔트로피. mask가 있으면 그 자리(정답 부분)만."""
        logits = self(ids[:, :-1])
        tgt = ids[:, 1:].clone()
        if mask is not None: tgt[~mask[:, 1:]] = 0
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=0)
