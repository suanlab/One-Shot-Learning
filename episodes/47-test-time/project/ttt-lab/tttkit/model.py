import math
import torch
from torch import nn
import torch.nn.functional as F


class Net(nn.Module):
    """BN이 있는 작은 CNN: 공유 몸통 + 도형 머리 + 회전 머리(보조 과제)."""
    def __init__(self, n_cls=6):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.cls, self.rot = nn.Linear(64, n_cls), nn.Linear(64, 4)

    def forward(self, x): return self.cls(self.body(x))


class GPT(nn.Module):
    """덧셈 풀이용 작은 GPT."""
    def __init__(self, vocab, d=96, layers=3, heads=4, ctx=24):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0., batch_first=True, norm_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(layer, layers); self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)
        self.register_buffer("mask", torch.triu(torch.full((ctx, ctx), float("-inf")), 1), persistent=False)

    def forward(self, ids):
        T = ids.shape[1]; x = self.tok(ids) + self.pos(torch.arange(T))
        return self.head(self.ln(self.tr(x, mask=self.mask[:T, :T], is_causal=True)))
