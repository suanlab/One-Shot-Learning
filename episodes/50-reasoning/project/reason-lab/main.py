"""reason-lab: 한 자리 수 계산 사슬로 배우는 추론 모델 (CPU 몇 분).

    uv run main.py cot [걸음]       # 생각하고 답하기 vs 바로 답하기 (연산 길이별 정답률)
    uv run main.py rl [걸음]        # 반은 생각 · 반은 바로 답하는 모델을 GRPO로 강화 → 생각 비율 · 정답률
    uv run main.py budget [걸음]    # 생각 예산(부분 계산 몇 개까지)에 따른 정답률
"""
import sys
import numpy as np
import torch

import rsnkit as rk

torch.set_num_threads(2)
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1500      # 지도 학습 걸음 (빨리 보려면 1000)
P = rk.make(50_000, (2, 8), seed=0); TEST = rk.make(300, (2, 8), seed=7)


def cot():
    T = {k: rk.make(200, (k, k), seed=100 + k) for k in range(2, 11)}
    for name, fmt in [("생각하고 답하기", rk.cot), ("바로 답하기", rk.direct)]:
        rk.set_seed(0); m = rk.GPT(rk.VOCAB); rk.sft(m, P, fmt, steps=STEPS)
        print(f"{name:8s}", " ".join(f"{k}:{rk.accuracy(T[k], rk.solve(m, T[k])):.0%}" for k in T), "(9 · 10은 학습 때 없던 길이)")


def report(m, tag):
    s = rk.solve(m, TEST, k=8, temp=1.0, seed=3); flat = [c for x in s for c in x]
    print(f"{tag:6s} 정답률 {rk.accuracy(TEST, s):.0%} · 생각 비율 {np.mean([rk.thinks(c) for c in flat]):.0%} · pass@8 {rk.pass_at(TEST, s, 8):.0%}")


def rl():
    rk.set_seed(0); m = rk.GPT(rk.VOCAB); rk.sft(m, P, rk.mixed, steps=STEPS); report(m, "RL 전")
    h = rk.grpo(m, P, lambda p, c: float(rk.correct(p, c)), steps=60, lr=1e-4)
    print(f"GRPO 60걸음 {h['seconds']:.0f}초"); report(m, "RL 후")


def budget():
    rk.set_seed(0); m = rk.GPT(rk.VOCAB); rk.sft(m, P, rk.cot, steps=STEPS); T8 = rk.make(300, (8, 8), seed=8)
    print("연산 8개 문제 · 생각 예산별 정답률:", " ".join(f"{b}:{rk.accuracy(T8, rk.solve(m, T8, budget=b)):.0%}" for b in range(9)))


if __name__ == "__main__":
    {"cot": cot, "rl": rl, "budget": budget}[sys.argv[1] if len(sys.argv) > 1 else "cot"]()
