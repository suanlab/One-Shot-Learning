"""지어낸 분류 데이터: 신호가 있는 특징 몇 개 + 잡음 특징 여러 개."""
import torch


def make(n, d_signal=5, d_noise=20, seed=0, imbalance=0.5, flip=0.1):
    """반환 X (n, d), y (n,). imbalance = 양성 비율, flip = 라벨 잡음 비율."""
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(n, generator=g) < imbalance).long()
    Xs = torch.randn(n, d_signal, generator=g) + (y[:, None] * 2 - 1) * 0.6
    Xn = torch.randn(n, d_noise, generator=g)
    flipm = torch.rand(n, generator=g) < flip; y = torch.where(flipm, 1 - y, y)
    return torch.cat([Xs, Xn], 1), y


def random_labels(n, d, seed=0):
    """특징도 라벨도 순수한 잡음 (어떤 방법도 50%를 넘으면 안 됨)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g), torch.randint(0, 2, (n,), generator=g)
