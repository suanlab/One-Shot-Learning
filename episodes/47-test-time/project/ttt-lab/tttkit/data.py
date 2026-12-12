"""가상 도형 그림(16×16, 6종)과 분포 이동. 외부 데이터 없음."""
import math
import numpy as np
import torch
import torch.nn.functional as F

SHAPES = ["원", "네모", "세모", "십자", "고리", "막대"]
S = 16


def _shape(k, cx, cy, r, th):
    y, x = torch.meshgrid(torch.linspace(-1, 1, S), torch.linspace(-1, 1, S), indexing="ij"); x, y = x - cx, y - cy
    c, s = math.cos(th), math.sin(th); u, v = c * x + s * y, -s * x + c * y
    if k == 0: m = (u ** 2 + v ** 2) < r ** 2
    elif k == 1: m = (u.abs() < r * .85) & (v.abs() < r * .85)
    elif k == 2: m = (v > -r * .6) & (v < r * 1.1 - 1.9 * u.abs())
    elif k == 3: m = ((u.abs() < r * .3) & (v.abs() < r)) | ((v.abs() < r * .3) & (u.abs() < r))
    elif k == 4: d = (u ** 2 + v ** 2).sqrt(); m = (d < r) & (d > r * .55)
    else: m = (u.abs() < r * 1.1) & (v.abs() < r * .3)
    return m.float()


def make_shapes(n, seed=0):
    g = np.random.default_rng(seed); X = torch.zeros(n, 1, S, S); y = g.integers(0, len(SHAPES), n)
    for i in range(n):
        r = g.uniform(.35, .6); cx, cy = g.uniform(-.85 + r, .85 - r, 2)
        X[i, 0] = _shape(int(y[i]), cx, cy, r, g.uniform(0, math.pi)) * g.uniform(.6, 1.)
    X = X + torch.as_tensor(g.normal(0, .05, X.shape), dtype=torch.float32)
    return X.clamp(0, 1), torch.as_tensor(y)


SHIFTS = ["잡음", "흐림", "어둡게", "밝은 배경", "반전"]


def shift(x, kind, level=1.0, seed=0):
    """시험 때만 생기는 분포 이동. level 0 ~ 1."""
    g = torch.Generator().manual_seed(seed)
    if kind == "잡음": return (x + torch.randn(x.shape, generator=g) * .35 * level).clamp(0, 1)
    if kind == "흐림":
        k = torch.tensor([1., 2., 1.]); k = (k[:, None] * k[None]) / 16; out = x
        for _ in range(int(round(1 + 3 * level))): out = F.conv2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), k.view(1, 1, 3, 3))
        return out
    if kind == "어둡게": return x * (1 - .75 * level)
    if kind == "밝은 배경": return (x + .5 * level).clamp(0, 1)
    if kind == "반전": return level * (1 - x) + (1 - level) * x
    raise ValueError(kind)


def rotate4(x):
    """보조 과제: 0 · 90 · 180 · 270도 돌리고 그 각도를 라벨로."""
    r = torch.randint(0, 4, (len(x),))
    return torch.stack([torch.rot90(x[i], int(r[i]), (1, 2)) for i in range(len(x))]), r
