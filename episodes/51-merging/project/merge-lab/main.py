"""merge-lab: 지어낸 과제 4개로 모델 병합과 지속 학습 (CPU 1 ~ 3분).

    uv run main.py merge       # 과제마다 미세 조정 → 평균 · 과제 산술 · TIES · DARE로 하나로 합치기
    uv run main.py continual   # 과제를 차례로 배우기: 그냥 · 재연 · EWC
"""
import sys
import torch

import mrgkit as mk

torch.set_num_threads(2)
W = mk.World(4); TR = {t: W.sample(t, 8000, seed=1) for t in range(4)}; TE = {t: W.sample(t, 2000, seed=2) for t in range(4)}


def pretrained():
    mk.set_seed(0); base = mk.Trunk(); mk.fit(base, mk.pre_head(), *W.pretrain_data(20000), steps=1500, loss="bce"); return base


def merge():
    base = pretrained(); ft, hd = {}, {}
    for t in range(4):
        ft[t], hd[t] = mk.clone(base), mk.head(); mk.fit(base, hd[t], *TR[t], steps=400, freeze=True); mk.fit(ft[t], hd[t], *TR[t], steps=1500, lr=1e-4, seed=t)
    taus = [mk.task_vector(base, ft[t]) for t in range(4)]
    show = lambda name, vec: print(f"{name:12s}", " ".join(f"{mk.acc(mk.load(mk.clone(base), vec), hd[t], *TE[t]):.0%}" for t in range(4)))  # noqa: E731
    print(f"{'과제별 미세 조정':12s}", " ".join(f"{mk.acc(ft[t], hd[t], *TE[t]):.0%}" for t in range(4)))
    show("평균", mk.average(list(ft.values()))); show("과제 산술 0.5", mk.arithmetic(base, taus, .5))
    show("TIES", mk.ties(base, taus, 1.0)); show("DARE", mk.dare(base, taus, .5))


def continual():
    base = pretrained()
    for name, kw in [("그냥", dict(method="plain")), ("재연 200개", dict(method="replay", buffer=200)), ("EWC", dict(method="ewc", lam=200.0))]:
        R = mk.sequential(mk.clone(base), W, [0, 1, 2, 3], steps=1500, **kw)
        print(f"{name:8s} 마지막에 과제별 정답률:", " ".join(f"{a:.0%}" for a in R[-1]))


if __name__ == "__main__":
    {"merge": merge, "continual": continual}[sys.argv[1] if len(sys.argv) > 1 else "merge"]()
