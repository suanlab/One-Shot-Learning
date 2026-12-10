"""임베딩 모델: 글자 하나 · 둘(바이그램)을 해시 칸에 넣어 평균한 벡터 (작은 문장 임베딩).
질문과 정답 문장의 벡터가 가까워지도록 대조 학습(InfoNCE, 배치 안의 다른 문장은 오답)."""
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def features(text, buckets):
    t = text.replace(" ", "_")
    grams = list(t) + [t[i:i + 2] for i in range(len(t) - 1)]
    return [hash_str(g) % buckets for g in grams]


def hash_str(s):
    h = 2166136261                                               # FNV-1a: 실행마다 같은 해시 (파이썬 hash는 매번 바뀜)
    for ch in s.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


class Encoder(nn.Module):
    def __init__(self, dim=64, buckets=8192):
        super().__init__()
        self.buckets = buckets
        self.emb = nn.EmbeddingBag(buckets, dim, mode="mean")
        nn.init.normal_(self.emb.weight, 0, .1)

    def forward(self, texts):
        idx = [torch.tensor(features(t, self.buckets)) for t in texts]
        offsets = torch.tensor([0] + [len(i) for i in idx[:-1]]).cumsum(0)
        return F.normalize(self.emb(torch.cat(idx), offsets), dim=-1)

    @torch.no_grad()
    def encode(self, texts, bs=512):
        self.eval()
        return torch.cat([self(texts[i:i + bs]) for i in range(0, len(texts), bs)]).numpy()


def train_encoder(enc, pairs, steps=600, bs=64, lr=0.05, temp=0.05, seed=0):
    """pairs: [(질문, 정답 문장)] → 대조 학습. 배치 안의 다른 정답 문장이 오답 역할."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    hist, t0 = [], time.time()
    for s in range(steps):
        enc.train()
        batch = [pairs[i] for i in rng.choice(len(pairs), bs, replace=False)]
        q, d = enc([a for a, _ in batch]), enc([b for _, b in batch])
        logits = q @ d.T / temp
        loss = F.cross_entropy(logits, torch.arange(bs))
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
    enc.eval()
    return dict(loss=hist, seconds=time.time() - t0)
