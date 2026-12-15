"""research-lab: 지어낸 분류 문제로 연구 습관 연습하기 (CPU 1분 안팎).

    uv run main.py seeds       # seed 10개로 두 방법 비교: 평균 · 신뢰 구간 · 짝지은 순열 검정
    uv run main.py leak        # 순수한 잡음에서 특징 선택 누수가 만드는 가짜 정답률
    uv run main.py peek        # 시험 데이터로 하이퍼파라미터를 고르면 생기는 낙관 편향
    uv run main.py multitest   # 차이 없는 비교 20번: 적어도 한 번 「유의」가 나올 확률
"""
import sys
import torch

import rlab as rl

torch.set_num_threads(2)


def run(cfg, seed):
    X, y = rl.data.make(300, seed=100 + seed); Xt, yt = rl.data.make(2000, seed=999)
    return rl.models.accuracy(rl.models.train(X, y, seed=seed, **cfg), Xt, yt)


def seeds():
    A = [run(dict(kind="mlp", dropout=0.0), s) for s in range(10)]; B = [run(dict(kind="mlp", dropout=0.3), s) for s in range(10)]
    for name, v in [("MLP", A), ("MLP + 드롭아웃", B)]:
        m, lo, hi = rl.stats.mean_ci(v); print(f"{name:10s} 평균 {m:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"짝지은 순열 검정 p = {rl.stats.paired_permutation(B, A):.3f} · seed별로 드롭아웃이 진 경우 {sum(b < a for a, b in zip(A, B))}/10")


def leak():
    X, y = rl.data.random_labels(100, 2000, seed=3)
    print(f"순수한 잡음 · 특징 2,000개 중 20개 선택 · 5겹 교차 검증: 누수 {rl.leak.cv_accuracy(X, y, leak=True):.0%} vs 올바름 {rl.leak.cv_accuracy(X, y, leak=False):.0%}")


def peek():
    X, y = rl.data.make(200, seed=5); Xt, yt = rl.data.make(200, seed=6); Xf, yf = rl.data.make(5000, seed=7); g = torch.Generator().manual_seed(0); res = []
    for i in range(40):
        cfg = dict(kind="mlp", lr=float(10 ** (-3 + 2 * torch.rand(1, generator=g))), hidden=int(16 * 2 ** torch.randint(0, 4, (1,), generator=g)), dropout=float(0.5 * torch.rand(1, generator=g)))
        m = rl.models.train(X, y, seed=i, **cfg); res.append((rl.models.accuracy(m, Xt, yt), rl.models.accuracy(m, Xf, yf)))
    best = max(res); print(f"40개 설정 중 시험 데이터로 고른 최고: 시험 {best[0]:.1%} → 새 데이터 {best[1]:.1%}")


def multitest():
    raw, bonf, _ = rl.stats.multiple_tests_sim(); print(f"차이 없는 비교 20번 중 적어도 하나 「유의」: 보정 없이 {raw:.0%} · Bonferroni {bonf:.0%}")


if __name__ == "__main__":
    {"seeds": seeds, "leak": leak, "peek": peek, "multitest": multitest}[sys.argv[1] if len(sys.argv) > 1 else "seeds"]()
