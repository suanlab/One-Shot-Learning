"""지속 학습: 과제를 차례로 배우며 옛 과제를 잊는 정도 · 재연 · EWC."""
import torch
import torch.nn.functional as F

from .train import fit, acc
from .model import head


def fisher(trunk, hd, X, Y, n=512):
    """대각 Fisher 정보: 옛 과제 손실의 기울기 제곱 평균 (파라미터의 중요도)."""
    F_ = [torch.zeros_like(p) for p in trunk.parameters()]
    for i in range(0, n, 32):
        trunk.zero_grad(); F.cross_entropy(hd(trunk(X[i:i + 32])), Y[i:i + 32]).backward()
        for f, p in zip(F_, trunk.parameters()): f += p.grad.detach() ** 2 * 32 / n
    trunk.zero_grad(); return F_


def ewc_penalty(trunk, anchors, lam):
    def reg(t):
        return lam / 2 * sum((f * (p - a) ** 2).sum() for F_, A in anchors for f, p, a in zip(F_, t.parameters(), A))
    return reg


def sequential(trunk, world, tasks, steps=600, method="plain", buffer=0, lam=0.0, n_train=8000, seed=0):
    """과제를 차례로 학습. 반환: 정답률 행렬 R[i][j] = i번째 과제를 배운 뒤 j번째 과제 정답률."""
    data = {t: world.sample(t, n_train, seed=1) for t in tasks}; test = {t: world.sample(t, 2000, seed=2) for t in tasks}
    heads, R, anchors, buf = {}, [], [], []
    for i, t in enumerate(tasks):
        heads[t] = head(trunk.d); X, Y = data[t]
        reg = ewc_penalty(trunk, anchors, lam) if method == "ewc" and anchors else None
        rep = [(heads[u], Xb, Yb) for u, Xb, Yb in buf] if method == "replay" and buf else None
        fit(trunk, heads[t], X, Y, steps=steps, reg=reg, replay=rep, seed=seed + i)
        if method == "ewc": anchors.append((fisher(trunk, heads[t], X, Y), [p.detach().clone() for p in trunk.parameters()]))
        if method == "replay" and buffer: buf.append((t, X[:buffer], Y[:buffer]))
        R.append([acc(trunk, heads[u], *test[u]) if u in heads else float("nan") for u in tasks])
    return R
