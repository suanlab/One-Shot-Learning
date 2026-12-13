"""학습 · 평가."""
import copy
import time
import torch
import torch.nn.functional as F


def set_seed(s):
    torch.manual_seed(s)


def fit(trunk, hd, X, Y, steps=600, bs=128, lr=1e-3, loss="ce", reg=None, seed=0, replay=None, freeze=False):
    """trunk와 hd를 함께 학습 (freeze=True면 머리만). reg(trunk) → 추가 손실(EWC 등). replay: [(head, X, Y), ...] 옛 과제 재연."""
    set_seed(seed); params = list(hd.parameters()) + ([] if freeze else list(trunk.parameters()))
    opt = torch.optim.Adam(params, lr=lr); t0 = time.time()
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(len(X), (bs,), generator=g); out = hd(trunk(X[i]))
        L = F.cross_entropy(out, Y[i]) if loss == "ce" else F.binary_cross_entropy_with_logits(out, Y[i])
        if replay:
            for h2, X2, Y2 in replay:
                j = torch.randint(len(X2), (bs // 2,), generator=g); L = L + F.cross_entropy(h2(trunk(X2[j])), Y2[j]) / len(replay)
        if reg is not None: L = L + reg(trunk)
        opt.zero_grad(); L.backward(); opt.step()
    return time.time() - t0


@torch.no_grad()
def acc(trunk, hd, X, Y):
    return float((hd(trunk(X)).argmax(1) == Y).float().mean())


@torch.no_grad()
def loss_of(trunk, hd, X, Y):
    return float(F.cross_entropy(hd(trunk(X)), Y))


def clone(m):
    return copy.deepcopy(m)
