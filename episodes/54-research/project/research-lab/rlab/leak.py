"""데이터 누수 재현: 특징 선택을 전체 데이터로 하면 순수한 잡음에서도 높은 정답률이 나옴."""
import torch

from .models import train, accuracy


def select_top(X, y, k):
    """라벨과 상관이 큰 특징 k개 (단순 상관 계수)."""
    Xc = X - X.mean(0); yc = (y.float() - y.float().mean())[:, None]
    r = (Xc * yc).sum(0) / (Xc.norm(dim=0) * yc.norm() + 1e-8); return r.abs().topk(k).indices


def cv_accuracy(X, y, k=20, folds=5, leak=True, seed=0):
    """leak=True: 전체 데이터로 특징을 고른 뒤 교차 검증 · False: 접마다 학습 부분으로만 고름."""
    n = len(X); g = torch.Generator().manual_seed(seed); perm = torch.randperm(n, generator=g); accs = []
    feats_all = select_top(X, y, k)
    for f in range(folds):
        te = perm[f * n // folds:(f + 1) * n // folds]; tr = torch.cat([perm[:f * n // folds], perm[(f + 1) * n // folds:]])
        feats = feats_all if leak else select_top(X[tr], y[tr], k)
        m = train(X[tr][:, feats], y[tr], kind="logreg", steps=300, seed=seed); accs.append(accuracy(m, X[te][:, feats], y[te]))
    return sum(accs) / len(accs)
