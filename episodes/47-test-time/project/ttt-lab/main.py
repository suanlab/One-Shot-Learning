"""ttt-lab: 시험 때 적응하기와 시험 때 계산 늘리기 (CPU 몇 분).

    uv run main.py adapt         # 깨끗한 그림으로 학습 → 다섯 가지 분포 이동에서 적응 방법 비교
    uv run main.py reason 16     # 네 자리 덧셈: 한 번 풀기 vs 16번 뽑아 다수결 · 자기 확신 · 검산기
"""
import sys
import numpy as np
import torch

import tttkit as tk

torch.set_num_threads(2)


def adapt():
    X, Y = tk.make_shapes(6000, 0); XT, YT = tk.make_shapes(2000, 1); m, h = tk.train_source(X, Y)
    acc = lambda p: float((p == YT).float().mean())                                  # noqa: E731
    print(f"{h['seconds']:.0f}초 · 깨끗한 시험 그림 {tk.accuracy(m, XT, YT):.0%}")
    print(f"{'이동':8s} 그대로  BN   TENT  TTT   TTA")
    for k in tk.SHIFTS:
        Xs = tk.shift(XT, k); r = [tk.accuracy(m, Xs, YT), acc(tk.bn_adapt(m, Xs)), acc(tk.tent(m, Xs, lr=5e-3)), acc(tk.ttt(m, Xs, steps=10, lr=3e-3)), acc(tk.tta(m, Xs))]
        print(f"{k:8s} " + "  ".join(f"{v:.0%}" for v in r))


def reason(n):
    m, h = tk.train_solver(steps=900); P = tk.make_problems(500, seed=7); pr, gold = [p for p, _ in P], [a for _, a in P]
    A, LP = tk.sample(m, pr, n)
    res = {"한 번 (탐욕)": np.mean([a == g for a, g in zip(tk.greedy(m, pr), gold)]),
           f"{n}번 중 다수결": np.mean([tk.vote(A[i]) == gold[i] for i in range(len(pr))]),
           f"{n}번 중 자기 확신": np.mean([A[i][int(LP[i].argmax())] == gold[i] for i in range(len(pr))]),
           f"{n}번 중 검산 통과": np.mean([next((a for a in A[i] if tk.check(pr[i], a)), A[i][0]) == gold[i] for i in range(len(pr))])}
    print(f"{h['seconds']:.0f}초 학습 · 시험 500문제"); [print(f"{k:14s} {v:.0%}") for k, v in res.items()]


if __name__ == "__main__":
    adapt() if sys.argv[1] == "adapt" else reason(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
