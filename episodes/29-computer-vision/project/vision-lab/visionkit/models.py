"""컴퓨터 비전 모델: MLP 기준선 · CNN · 잔차 CNN · 비전 트랜스포머 · U-Net · 격자 검출기 · 작은 CLIP."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MLP(nn.Module):
    """픽셀을 한 줄로 펴서 완전 연결층으로 (위치 정보를 버림)"""

    def __init__(self, n_in=3 * 32 * 32, hidden=(256, 128), n_out=4):
        super().__init__()
        layers, d = [nn.Flatten()], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]; d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, n_out))

    def forward(self, x):
        return self.net(x)


def conv_bn(c_in, c_out, stride=1):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


class SmallCNN(nn.Module):
    """(합성곱 → BN → ReLU) × 2 → 최대 풀링을 세 번, 전역 평균 풀링 → 분류"""

    def __init__(self, n_out=4, ch=(16, 32, 64)):
        super().__init__()
        stages, c = [], 3
        for k in ch:
            stages.append(nn.Sequential(conv_bn(c, k), conv_bn(k, k), nn.MaxPool2d(2))); c = k
        self.stages = nn.ModuleList(stages)
        self.head = nn.Linear(c, n_out)

    def features(self, x):
        maps = []
        for s in self.stages:
            x = s(x); maps.append(x)
        return maps

    def forward(self, x):
        return self.head(self.features(x)[-1].mean((2, 3)))


class ResBlock(nn.Module):
    """잔차 블록: y = ReLU(x + F(x)), 크기가 바뀌면 1×1 합성곱으로 지름길을 맞춤"""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                               nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return F.relu(self.skip(x) + self.f(x))


class TinyResNet(nn.Module):
    def __init__(self, n_out=4, ch=(16, 32, 64)):
        super().__init__()
        self.stem = conv_bn(3, ch[0])
        blocks, c = [], ch[0]
        for i, k in enumerate(ch):
            blocks += [ResBlock(c, k, 1 if i == 0 else 2), ResBlock(k, k)]; c = k
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(c, n_out)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean((2, 3)))


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.last_attn = None

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1) / math.sqrt(self.dk)).softmax(-1)
        self.last_attn = a.detach()
        return self.proj((a @ v).transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, heads, dropout=.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.ff(self.ln2(x)))


class ViT(nn.Module):
    """비전 트랜스포머: 이미지를 patch×patch 조각으로 잘라 토큰처럼 → [CLS] + 위치 임베딩 → 블록 → 분류"""

    def __init__(self, img=32, patch=4, d=64, heads=4, layers=4, n_out=4):
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv2d(3, d, patch, patch)              # 조각마다 선형 변환 = 보폭이 patch인 합성곱
        n = (img // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * .02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2)            # (B, 조각 수, d)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        for b in self.blocks:
            t = b(t)
        return self.head(self.ln(t)[:, 0])


class UNet(nn.Module):
    """U-Net: 줄이며 「무엇」을 보고(인코더), 키우며 「어디」를 되살리고(디코더), 같은 크기끼리 이어 붙임(스킵)"""

    def __init__(self, n_cls=5, base=16):
        super().__init__()
        self.d1, self.d2, self.d3 = (nn.Sequential(conv_bn(c, k), conv_bn(k, k)) for c, k in [(3, base), (base, base * 2), (base * 2, base * 4)])
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.u2 = nn.Sequential(conv_bn(base * 4, base * 2), conv_bn(base * 2, base * 2))
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.u1 = nn.Sequential(conv_bn(base * 2, base), conv_bn(base, base))
        self.out = nn.Conv2d(base, n_cls, 1)

    def forward(self, x):
        a = self.d1(x); b = self.d2(F.max_pool2d(a, 2)); c = self.d3(F.max_pool2d(b, 2))
        b = self.u2(torch.cat([self.up2(c), b], 1))
        a = self.u1(torch.cat([self.up1(b), a], 1))
        return self.out(a)                                      # (B, 종류 수, H, W): 픽셀마다 점수


class GridDetector(nn.Module):
    """YOLO처럼: 이미지를 S×S 칸으로 나눠 칸마다 [물체 있음, 중심 x · y(칸 안), 너비 · 높이(이미지 대비), 종류 점수]"""

    def __init__(self, n_cls=4, S=8, ch=(16, 32, 64)):
        super().__init__()
        self.S, self.n_cls = S, n_cls
        layers, c = [], 3
        for k in ch:
            layers += [conv_bn(c, k), conv_bn(k, k), nn.MaxPool2d(2)]; c = k
        self.backbone = nn.Sequential(*layers)                  # 64 → 8
        self.head = nn.Sequential(conv_bn(c, c), nn.Conv2d(c, 5 + n_cls, 1))

    def forward(self, x):
        return self.head(self.backbone(x)).permute(0, 2, 3, 1)  # (B, S, S, 5 + 종류)


class TinyCLIP(nn.Module):
    """그림 인코더(CNN)와 글 인코더(단어 임베딩 평균)를 같은 공간에 놓고, 짝이 맞는 쌍만 가깝게"""

    def __init__(self, vocab_size, d=32):
        super().__init__()
        self.img = SmallCNN(n_out=d)
        self.txt = nn.EmbeddingBag(vocab_size, 48, mode="mean")
        self.txt_proj = nn.Sequential(nn.Linear(48, 64), nn.ReLU(), nn.Linear(64, d))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def encode_image(self, x):
        return F.normalize(self.img(x), dim=-1)

    def encode_text(self, ids):
        return F.normalize(self.txt_proj(self.txt(ids)), dim=-1)

    def forward(self, x, ids):
        logits = self.logit_scale.exp() * self.encode_image(x) @ self.encode_text(ids).T
        y = torch.arange(len(x))
        return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
