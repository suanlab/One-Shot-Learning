"""작은 분류기: 로지스틱 회귀 · MLP (학습 설정을 바꿔 가며 실험하기 위함)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_model(kind, d, hidden=64, dropout=0.0):
    if kind == "logreg": return nn.Linear(d, 2)
    return nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 2))


def train(X, y, kind="mlp", steps=300, lr=1e-2, wd=0.0, hidden=64, dropout=0.0, seed=0, bs=64):
    torch.manual_seed(seed); m = make_model(kind, X.shape[1], hidden, dropout); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(len(X), (bs,), generator=g); loss = F.cross_entropy(m(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m


@torch.no_grad()
def predict(m, X):
    return m(X).argmax(1)


def accuracy(m, X, y):
    return float((predict(m, X) == y).float().mean())


def balanced_accuracy(m, X, y):
    p = predict(m, X); return float(sum(((p == c) & (y == c)).sum() / (y == c).sum().clamp(min=1) for c in (0, 1)) / 2)
