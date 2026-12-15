"""PyTorch만으로 만든 작은 GPT (해석용): 층마다 잔차 흐름 · 어텐션 · MLP 출력을 꺼내 보고, 바꿔 끼울 수 있음.

    logits = model(ids, cache=c)                 # c에 resid[l] · att[l] · mlp[l] 저장
    logits = model(ids, edit=fn)                 # fn(l, x) → x : 블록 l에 들어가기 전 잔차를 바꿈 (패칭 · steering)
    logits = model(ids, head_mask={(l, h): 0})   # 어텐션 헤드 끄기
"""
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

    def forward(self, x, hmask=None):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, self.h, self.dk).transpose(1, 2) for t in self.qkv(x).split(D, -1)]
        att = ((q @ k.transpose(-1, -2)) / math.sqrt(self.dk)).masked_fill(~self.mask[:T, :T], float("-inf")).softmax(-1)
        z = att @ v                                                   # (B, h, T, dk)
        if hmask is not None: z = z * hmask.view(1, -1, 1, 1)
        return self.out(z.transpose(1, 2).reshape(B, T, D)), att


class Block(nn.Module):
    def __init__(self, d, heads, ctx):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads, ctx)
        self.fc, self.proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x, hmask=None):
        a, att = self.att(self.ln1(x), hmask)
        x = x + a
        h = F.gelu(self.fc(self.ln2(x)))                              # MLP 안쪽 (ROME은 여기 다음 proj를 고침)
        m = self.proj(h)
        return x + m, att, m, h


class GPT(nn.Module):
    def __init__(self, vocab, d=64, layers=4, heads=4, ctx=32):
        super().__init__()
        self.ctx, self.L, self.H = ctx, layers, heads
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads, ctx) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, .02)
            if getattr(m, "bias", None) is not None: nn.init.zeros_(m.bias)

    def embed(self, ids):
        return self.tok(ids) + self.pos(torch.arange(ids.shape[1]))

    def forward(self, ids=None, cache=None, edit=None, head_mask=None, x=None):
        """ids 대신 임베딩 x를 직접 넣을 수도 있음 (기여도 계산용)."""
        if x is None: x = self.embed(ids)
        for l, b in enumerate(self.blocks):
            if edit is not None: x = edit(l, x)
            if cache is not None: cache.setdefault("resid", []).append(x.detach())
            hm = None
            if head_mask:
                hm = torch.ones(self.H)
                for (ll, hh), v in head_mask.items():
                    if ll == l: hm[hh] = v
            x, att, m, h = b(x, hm)
            if cache is not None:
                cache.setdefault("att", []).append(att.detach()); cache.setdefault("mlp", []).append(m.detach())
                cache.setdefault("hid", []).append(h.detach())
        if edit is not None: x = edit(self.L, x)
        if cache is not None: cache.setdefault("resid", []).append(x.detach())
        return self.head(self.ln(x))

    def loss(self, ids):
        logits = self(ids[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), ignore_index=0)
