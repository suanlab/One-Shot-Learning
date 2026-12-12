"""시험 때 적응하기: BN 통계 · 엔트로피 최소화(TENT) · 자기 지도 보조 과제(TTT) · 증강 평균(TTA)."""
import copy
import time
import torch
import torch.nn.functional as F
from torch import nn

from .data import rotate4
from .model import Net


def _aug(x):
    sh = torch.randint(-2, 3, (2,)); x = torch.roll(x, tuple(sh.tolist()), (2, 3))
    return x.flip(-1) if torch.rand(1) < .5 else x


def train_source(X, Y, steps=1200, bs=128, lr=2e-3, aux=True, seed=0):
    """원래 분포(깨끗한 그림)에서 학습. aux=True면 회전 맞히기 보조 과제를 함께 (TTT에 필요)."""
    torch.manual_seed(seed); m = Net(); opt = torch.optim.Adam(m.parameters(), lr); t0 = time.time(); hist = []
    for i in range(steps):
        b = torch.randint(0, len(X), (bs,)); x = _aug(X[b]); loss = F.cross_entropy(m(x), Y[b])
        if aux: xr, r = rotate4(x); loss = loss + F.cross_entropy(m.rot(m.body(xr)), r)
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(float(loss.detach()))
    return m.eval(), dict(loss=hist, seconds=time.time() - t0)


@torch.no_grad()
def accuracy(m, X, Y, bs=500):
    return float(torch.cat([m(X[i:i + bs]).argmax(1) == Y[i:i + bs] for i in range(0, len(X), bs)]).float().mean())


def _bn_train(m):
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d): mod.train()
    return m


def bn_adapt(m, X, bs=200):
    """BN 통계만 시험 배치로 바꿈 (학습 없음). 배치마다 그 배치의 평균 · 분산으로 정규화."""
    m = _bn_train(copy.deepcopy(m)); preds = []
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d): mod.momentum = 1.0
    with torch.no_grad():
        for i in range(0, len(X), bs): preds.append(m(X[i:i + bs]).argmax(1))
    return torch.cat(preds)


def entropy(logits): p = logits.softmax(1); return -(p * logits.log_softmax(1)).sum(1)


def tent(m, X, bs=200, steps=1, lr=1e-3, model_out=False, filt=None):
    """TENT: 시험 배치의 예측 엔트로피를 줄이도록 BN의 크기 · 이동(γ, β)만 고침. 배치마다 예측하고 바로 적응(온라인)."""
    m = _bn_train(copy.deepcopy(m)); params = [p for mod in m.modules() if isinstance(mod, nn.BatchNorm2d) for p in (mod.weight, mod.bias)]
    for p in m.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr); preds = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        for s in range(steps):
            out = m(x); e = entropy(out)
            if filt is not None: e = e[e < filt]                       # 확신 있는 예만 (EATA 비슷)
            if s == 0: preds.append(out.argmax(1).detach())
            if len(e): opt.zero_grad(); e.mean().backward(); opt.step()
    return (torch.cat(preds), m) if model_out else torch.cat(preds)


def ttt(m, X, bs=200, steps=3, lr=1e-3):
    """TTT: 시험 배치를 돌려 「몇 도 돌렸나」를 맞히도록 몸통을 고친 뒤 예측. 배치마다 원래 가중치에서 다시 시작."""
    preds = []
    for i in range(0, len(X), bs):
        mm = _bn_train(copy.deepcopy(m)); opt = torch.optim.SGD(mm.body.parameters(), lr=lr * 10, momentum=.9); x = X[i:i + bs]
        for _ in range(steps):
            xr, r = rotate4(x); loss = F.cross_entropy(mm.rot(mm.body(xr)), r); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): preds.append(mm(x).argmax(1))
    return torch.cat(preds)


@torch.no_grad()
def tta(m, X, n=8, bs=500):
    """테스트 시간 증강: 여러 보기의 확률을 평균 (가중치는 그대로)."""
    out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs]; p = m(x).softmax(1)
        for _ in range(n - 1): p = p + m(_aug(x)).softmax(1)
        out.append(p.argmax(1))
    return torch.cat(out)


def continual(m, stream, Ys, method="tent", bs=200, reset=False, filt=None, lr=1e-3):
    """분포가 차례로 바뀌는 시험 흐름. 구간마다 정답률. reset=True면 구간마다 원래 가중치로 (구간 경계를 안다고 가정)."""
    cur = copy.deepcopy(m); accs = []
    for X, Y in zip(stream, Ys):
        if reset: cur = copy.deepcopy(m)
        if method == "none": accs.append(accuracy(m, X, Y)); continue
        if method == "bn": accs.append(float((bn_adapt(m, X, bs) == Y).float().mean())); continue
        p, cur = tent(cur, X, bs=bs, model_out=True, filt=filt, lr=lr); cur.eval(); accs.append(float((p == Y).float().mean()))
    return accs
