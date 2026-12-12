"""가상 도형 이미지(16×16)와 공 굴리기 세계. 외부 데이터 없음."""
import math
import numpy as np
import torch
import torch.nn.functional as F

SHAPES = ["원", "네모", "세모", "십자", "고리", "막대"]
S = 16


def _grid():
    y, x = torch.meshgrid(torch.linspace(-1, 1, S), torch.linspace(-1, 1, S), indexing="ij")
    return x, y


def _shape(k, cx, cy, r, th):
    x, y = _grid(); x, y = x - cx, y - cy
    c, s = math.cos(th), math.sin(th); u, v = c * x + s * y, -s * x + c * y
    if k == 0: m = (u ** 2 + v ** 2) < r ** 2
    elif k == 1: m = (u.abs() < r * .85) & (v.abs() < r * .85)
    elif k == 2: m = (v > -r * .6) & (v < r * 1.1 - 1.9 * u.abs())
    elif k == 3: m = ((u.abs() < r * .3) & (v.abs() < r)) | ((v.abs() < r * .3) & (u.abs() < r))
    elif k == 4: d = (u ** 2 + v ** 2).sqrt(); m = (d < r) & (d > r * .55)
    else: m = (u.abs() < r * 1.1) & (v.abs() < r * .3)
    return m.float()


def make_shapes(n, seed=0):
    """도형 n장 → (이미지 n×1×16×16, 라벨 n). 위치 · 크기 · 회전 · 밝기 · 잡음이 제각각."""
    g = np.random.default_rng(seed); X = torch.zeros(n, 1, S, S); y = g.integers(0, len(SHAPES), n)
    for i in range(n):
        r = g.uniform(.35, .6); cx, cy = g.uniform(-.85 + r, .85 - r, 2)
        X[i, 0] = _shape(int(y[i]), cx, cy, r, g.uniform(0, math.pi)) * g.uniform(.6, 1.)
    X = X + torch.as_tensor(g.normal(0, .05, X.shape), dtype=torch.float32)
    return X.clamp(0, 1), torch.as_tensor(y)


def augment(x, strength=1.0):
    """같은 그림의 다른 보기: 이동 · 뒤집기 · 밝기 · 잡음 · 지우기."""
    n = len(x); s = strength
    sh = (torch.randint(-3, 4, (n, 2)) * s).round().long()
    out = torch.stack([torch.roll(x[i], tuple(sh[i].tolist()), (1, 2)) for i in range(n)])
    flip = torch.rand(n) < .5; out[flip] = out[flip].flip(-1)
    out = out * (1 + (torch.rand(n, 1, 1, 1) - .5) * .6 * s) + torch.randn_like(out) * .08 * s
    if s > 0:
        for i in torch.nonzero(torch.rand(n) < .3 * s).flatten():
            a, b = torch.randint(0, S - 4, (2,)); out[i, :, a:a + 4, b:b + 4] = 0
    return out.clamp(0, 1)


def mask_patches(x, ratio=.6, p=4):
    """4×4 조각 16개 중 ratio만큼 가림 → (가린 이미지, 가림 표시 n×16)."""
    n = len(x); k = (S // p) ** 2; m = torch.rand(n, k).argsort(1) < int(k * ratio)
    mm = m.view(n, 1, S // p, S // p).float().repeat_interleave(p, 2).repeat_interleave(p, 3)
    return x * (1 - mm), m


class Ball:
    """상자 속 공: 상태 (x, y, vx, vy), 행동 = 힘 (ax, ay) ∈ [-1, 1]². 관찰은 16×16 그림."""
    def __init__(self, seed=0): self.g = np.random.default_rng(seed); self.reset()

    def reset(self):
        self.s = np.r_[self.g.uniform(-.7, .7, 2), self.g.uniform(-.05, .05, 2)]; return self.obs()

    def step(self, a):
        x, y, vx, vy = self.s; a = np.clip(a, -1, 1)
        vx, vy = .9 * vx + .04 * a[0], .9 * vy + .04 * a[1]; x, y = x + vx, y + vy
        if abs(x) > .8: x, vx = np.sign(x) * .8, -vx * .5
        if abs(y) > .8: y, vy = np.sign(y) * .8, -vy * .5
        self.s = np.array([x, y, vx, vy]); return self.obs()

    def obs(self, s=None):
        x, y = (self.s if s is None else s)[:2]; gx, gy = _grid()
        return torch.exp(-((gx - x) ** 2 + (gy - y) ** 2) / .03)[None].float()
