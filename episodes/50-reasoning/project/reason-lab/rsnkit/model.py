"""작은 GPT (인과 트랜스포머)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__(); self.h = heads; self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape; q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(y); return x + self.ff(self.n2(x))


class GPT(nn.Module):
    def __init__(self, vocab, ctx=64, d=128, layers=4, heads=4):
        super().__init__(); self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)]); self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, ids, offset=0):
        """offset: 위치 번호를 밀어서 시작 (학습 때 무작위로 주면 모든 위치를 고르게 배움)."""
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1]) + offset)
        for b in self.blocks: x = b(x)
        return self.head(self.ln(x))
