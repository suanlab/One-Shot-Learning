"""PyTorch만으로 만든 작은 멀티모달 모델: 그림 인코더 · 글 인코더 · CLIP · 융합 VQA · 캡셔너 · 시각 언어 모델 · 글 → 그림 디코더."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """32 × 32 그림 → 8 × 8 = 64개 조각 특징 (d차원) + 최대 풀링 벡터."""
    def __init__(self, d=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(64, d, 3, padding=1), nn.ReLU())
        self.pos = nn.Parameter(torch.randn(1, 64, d) * .02)

    def forward(self, x):
        f = self.net(x).flatten(2).transpose(1, 2) + self.pos       # (B, 64, d)
        return f, f.max(1).values                                    # 최대 풀링: 어디에 있든 「무엇이 있나」를 잡음


class TextEncoder(nn.Module):
    """단어 번호 → 작은 트랜스포머 2층 → 단어 특징 + 평균 벡터 (패딩 제외)."""
    def __init__(self, vocab, d=128, L=16, layers=2):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d, padding_idx=0), nn.Parameter(torch.randn(1, L, d) * .02)
        layer = nn.TransformerEncoderLayer(d, 4, d * 2, dropout=.1, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, ids):
        pad = ids == 0
        h = self.tf(self.emb(ids) + self.pos[:, :ids.shape[1]], src_key_padding_mask=pad)
        m = (~pad).float().unsqueeze(-1)
        return h, (h * m).sum(1) / m.sum(1).clamp(min=1)


class CLIP(nn.Module):
    """그림 · 글을 같은 공간(dim)에 놓고, 짝은 가깝게 · 짝 아닌 것은 멀게 (대조 학습)."""
    def __init__(self, vocab, d=128, dim=64):
        super().__init__()
        self.img, self.txt = ImageEncoder(d), TextEncoder(vocab, d)
        self.pi, self.pt = nn.Linear(d, dim), nn.Linear(d, dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / .07)))

    def encode_image(self, x):
        return F.normalize(self.pi(self.img(x)[1]), dim=-1)

    def encode_text(self, ids):
        return F.normalize(self.pt(self.txt(ids)[1]), dim=-1)

    def forward(self, x, ids):
        zi, zt = self.encode_image(x), self.encode_text(ids)
        logits = self.logit_scale.exp().clamp(max=100) * zi @ zt.T
        y = torch.arange(len(x))
        return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2, logits


class VQA(nn.Module):
    """질문 + 그림 → 답. fusion: 'image'(그림만) · 'text'(질문만) · 'concat'(평균 벡터 이어 붙이기) · 'cross'(교차 어텐션)."""
    def __init__(self, vocab, n_ans, fusion="cross", d=128):
        super().__init__()
        self.fusion = fusion
        self.img, self.txt = ImageEncoder(d), TextEncoder(vocab, d)
        self.att = nn.MultiheadAttention(d, 4, batch_first=True)
        d_in = {"image": d, "text": d, "concat": 2 * d, "cross": 2 * d}[fusion]
        self.head = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Linear(d, n_ans))
        self.last_att = None

    def forward(self, x, q):
        fi, vi = self.img(x)
        ft, vt = self.txt(q)
        if self.fusion == "image": h = vi
        elif self.fusion == "text": h = vt
        elif self.fusion == "concat": h = torch.cat([vi, vt], -1)
        else:
            a, w = self.att(ft, fi, fi, need_weights=True)                  # 질문 단어가 그림 조각에 어텐션
            self.last_att = w.detach()                                        # (B, 질문 길이, 64)
            m = (q != 0).float().unsqueeze(-1)
            h = torch.cat([(a * m).sum(1) / m.sum(1).clamp(min=1), vt], -1)
        return self.head(h)


class Captioner(nn.Module):
    """그림 조각 64개를 보며(교차 어텐션) 설명을 한 단어씩 (인과 트랜스포머 디코더 2층)."""
    def __init__(self, vocab, d=128, L=24, layers=2):
        super().__init__()
        self.img = ImageEncoder(d)
        self.emb, self.pos = nn.Embedding(vocab, d, padding_idx=0), nn.Parameter(torch.randn(1, L, d) * .02)
        layer = nn.TransformerDecoderLayer(d, 4, d * 2, dropout=.1, batch_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.out = nn.Linear(d, vocab)

    def forward(self, x, ids):
        mem, _ = self.img(x)
        T = ids.shape[1]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        h = self.dec(self.emb(ids) + self.pos[:, :T], mem, tgt_mask=causal, tgt_key_padding_mask=ids == 0)
        return self.out(h)

    @torch.no_grad()
    def generate(self, x, max_len=20):
        self.eval()
        ids = torch.ones(len(x), 1, dtype=torch.long)                 # <s>
        for _ in range(max_len):
            nxt = self(x, ids)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
            if (ids == 2).any(1).all(): break
        return ids[:, 1:]


class VLM(nn.Module):
    """시각 언어 모델(LLaVA 축소판): 그림 인코더(CNN)의 8 × 8 특징 격자를 g × g로 묶어 「그림 토큰」을 만들고,
    프로젝터(MLP)로 글 임베딩 공간에 옮긴 뒤 글 토큰 앞에 붙여 하나의 인과 트랜스포머가 읽음. grid=8 → 그림 토큰 64개 · 4 → 16개 · 2 → 4개 · 1 → 1개."""
    def __init__(self, vocab, grid=4, d=128, L=16, layers=2, vision=None):
        super().__init__()
        self.n_img = grid * grid
        self.enc = vision if vision is not None else ImageEncoder(d)     # LLaVA처럼 학습된 CLIP 그림 인코더를 가져와 얼려 둘 수 있음
        if vision is not None:
            for p in self.enc.parameters(): p.requires_grad_(False)
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))   # 프로젝터: 그림 특징 → 글 토큰 공간
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, self.n_img + L, d) * .02)
        layer = nn.TransformerEncoderLayer(d, 4, d * 2, dropout=.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, vocab))

    def image_tokens(self, x):
        f = self.enc.net(x)                                               # (B, d, 8, 8)
        return self.proj(self.pool(f).flatten(2).transpose(1, 2))         # (B, g², d)

    def forward(self, x, ids):
        v = self.image_tokens(x)
        h = torch.cat([v, self.emb(ids)], 1)
        T = h.shape[1]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        h = self.tf(h + self.pos[:, :T], mask=causal)
        return self.out(h[:, self.n_img:])                                # 글 자리의 다음 토큰 예측

    @torch.no_grad()
    def answer(self, x, prompt_ids, max_len=4):
        """prompt_ids: (B, P) 「<s> 질문 답」까지 → 답 토큰들"""
        self.eval()
        ids = prompt_ids
        for _ in range(max_len):
            nxt = self(x, ids)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
        return ids[:, prompt_ids.shape[1]:]


class TextToImage(nn.Module):
    """CLIP 글 벡터 → 32 × 32 그림 (unCLIP 축소판: 글 벡터를 조건으로 그림을 그리는 디코더)."""
    def __init__(self, dim=64):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 128 * 16))
        self.net = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1))

    def forward(self, z):
        # +2.5: 처음부터 밝은 배경(≈ 0.92) 근처에서 출발 → sigmoid가 1에 붙어 전부 흰색이 되는 것을 막음
        return torch.sigmoid(self.net(self.fc(z).view(-1, 128, 4, 4)) + 2.5)
