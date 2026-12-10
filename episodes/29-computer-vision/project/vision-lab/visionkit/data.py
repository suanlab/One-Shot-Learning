"""이미지 배열 → 텐서 · DataLoader, 증강."""
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shapes import make_classification  # noqa: E402

MEAN, STD = 0.5, 0.25


def set_seed(seed: int = 29):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def to_tensor(X: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 → (N, 3, H, W) float, 대략 평균 0 · 표준편차 1로"""
    return (torch.tensor(X).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


def to_image(t: torch.Tensor) -> np.ndarray:
    """정규화된 (3, H, W) 텐서 → 그림으로 그릴 (H, W, 3) 0 ~ 1"""
    return (t.detach().cpu() * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


def shape_splits(n=6000, size=32, seed=29, kinds=None):
    """도형 분류: 학습 60% · 검증 20% · 평가 20%"""
    kw = {"kinds": kinds} if kinds else {}
    X, y, cols = make_classification(n, size, seed, **kw)
    X = to_tensor(X); y = torch.tensor(y)
    a, b = int(n * .6), int(n * .8)
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


def loaders(splits, batch_size=64):
    return [DataLoader(TensorDataset(*s), batch_size=batch_size, shuffle=(i == 0)) for i, s in enumerate(splits)]


def augment(x: torch.Tensor, max_shift=4, flip=True, rotate=True) -> torch.Tensor:
    """배치 증강: 좌우 뒤집기 · 90도 회전 · 평행 이동 (이미지마다 다르게)"""
    x = x.clone()
    for i in range(len(x)):
        if flip and random.random() < .5:
            x[i] = x[i].flip(-1)
        if rotate:
            x[i] = torch.rot90(x[i], random.randint(0, 3), (1, 2))
        dx, dy = random.randint(-max_shift, max_shift), random.randint(-max_shift, max_shift)
        x[i] = torch.roll(x[i], (dy, dx), (1, 2))
    return x
