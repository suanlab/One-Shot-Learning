"""시간 순서를 지키는 분할 · 정규화 · 슬라이딩 창."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed=30):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def time_split(df, val_days=60, test_days=60):
    """섞지 않고 시간 순서대로: 학습 | 검증 | 평가."""
    n_val, n_test = val_days * 24, test_days * 24
    return df.iloc[:-(n_val + n_test)], df.iloc[-(n_val + n_test):-n_test], df.iloc[-n_test:]


class Scaler:
    """학습 구간의 평균 · 표준편차만으로 정규화 (검증 · 평가 구간 정보가 새지 않게)."""

    def fit(self, a):
        a = np.asarray(a, dtype=float)
        self.mean, self.std = a.mean(0), a.std(0) + 1e-8
        return self

    def transform(self, a):
        return (np.asarray(a, dtype=float) - self.mean) / self.std

    def inverse(self, a, col=0):
        m = self.mean if np.ndim(self.mean) == 0 else self.mean[col]
        s = self.std if np.ndim(self.std) == 0 else self.std[col]
        return np.asarray(a) * s + m


def make_windows(a, L=168, H=24, step=1, target=0):
    """a: (T, C) 배열 → X: (N, L, C) 지난 L시간, Y: (N, H) 다음 H시간의 목표 열."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    starts = np.arange(0, len(a) - L - H + 1, step)
    X = np.stack([a[s:s + L] for s in starts])
    Y = np.stack([a[s + L:s + L + H, target] for s in starts])
    return torch.tensor(X), torch.tensor(Y)


def loaders(splits, batch_size=64):
    out = []
    for i, (X, Y) in enumerate(splits):
        out.append(DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=(i == 0)))
    return out
