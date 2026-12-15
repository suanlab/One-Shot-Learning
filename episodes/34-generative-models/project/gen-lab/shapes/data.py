"""실습용 가상 데이터 (실제 데이터 아님).

- make_shapes: 16 × 16 흑백 도형 그림. 원 · 네모 · 세모 · 십자 4종, 위치 · 크기 · 굵기가 조금씩 다름.
- make_2d: 2차원 점 구름 (두 달 · 나선 · 고리 · Gaussian 8개).
"""
import numpy as np

CLASSES = ["원", "네모", "세모", "십자"]


def _draw(kind, cx, cy, r, th, rot, S=64):
    yy, xx = np.mgrid[0:S, 0:S] / S
    x, y = xx - cx, yy - cy
    c, s = np.cos(rot), np.sin(rot)
    u, v = c * x + s * y, -s * x + c * y
    if kind == 0:                                     # 원 (테두리)
        d = np.abs(np.sqrt(u ** 2 + v ** 2) - r)
        return (d < th).astype(np.float32)
    if kind == 1:                                     # 네모 (테두리)
        m = np.maximum(np.abs(u), np.abs(v))
        return (np.abs(m - r * .85) < th).astype(np.float32)
    if kind == 2:                                     # 세모 (속이 찬)
        h = r * 1.35
        inside = (v < h * .5) & (v > -h + 2 * np.abs(u) * 1.15)
        return inside.astype(np.float32)
    # 십자
    return (((np.abs(u) < th * 1.2) & (np.abs(v) < r)) | ((np.abs(v) < th * 1.2) & (np.abs(u) < r))).astype(np.float32)


def make_shapes(n=6000, size=16, seed=34):
    """→ x (n, 1, size, size) 0 ~ 1, y (n,) 0 ~ 3."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 4
    rng.shuffle(y)
    S = size * 4
    x = np.zeros((n, 1, size, size), np.float32)
    for i, k in enumerate(y):
        r = rng.uniform(.22, .34)
        cx, cy = rng.uniform(.5 - (.45 - r) * .8, .5 + (.45 - r) * .8, 2)
        th = rng.uniform(.045, .07)
        rot = rng.uniform(-.35, .35) if k in (1, 2, 3) else 0
        big = _draw(k, cx, cy, r, th, rot, S)
        x[i, 0] = big.reshape(size, 4, size, 4).mean((1, 3))      # 4배로 그려 줄여서 부드럽게
    return x, y


def make_2d(name="moons", n=2000, seed=34):
    rng = np.random.default_rng(seed)
    if name == "moons":
        t = rng.uniform(0, np.pi, n)
        a = rng.random(n) < .5
        x = np.where(a, np.cos(t), 1 - np.cos(t))
        yv = np.where(a, np.sin(t), .5 - np.sin(t))
        p = np.c_[x - .5, yv - .25] * 1.6
    elif name == "spiral":
        t = np.sqrt(rng.random(n)) * 3.5 * np.pi
        p = np.c_[t * np.cos(t), t * np.sin(t)] / 6
    elif name == "rings":
        r = np.where(rng.random(n) < .5, .8, 1.8)
        t = rng.uniform(0, 2 * np.pi, n)
        p = np.c_[r * np.cos(t), r * np.sin(t)]
    else:                                             # gaussians8
        k = rng.integers(0, 8, n)
        ang = k * np.pi / 4
        p = np.c_[2 * np.cos(ang), 2 * np.sin(ang)]
        return (p + rng.normal(0, .12, (n, 2))).astype(np.float32), k
    return (p + rng.normal(0, .05, (n, 2))).astype(np.float32), None
