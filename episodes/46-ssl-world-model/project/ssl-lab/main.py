"""ssl-lab: 라벨 없이 배우는 표현과 월드 모델 (CPU 몇 분).

    uv run main.py ssl simclr      # 방법 하나로 사전 학습 → linear probe (ae · simclr · simsiam · vicreg · mae · jepa)
    uv run main.py world           # 공 굴리기 월드 모델 학습 → 상상 오차 · 계획 성공률
"""
import sys
import numpy as np
import torch

import sslkit as sk

torch.set_num_threads(2)
X, Y = sk.make_shapes(6000, seed=0); XT, YT = sk.make_shapes(2000, seed=1)
METHODS = dict(ae=sk.train_ae, simclr=sk.train_simclr, simsiam=sk.train_simsiam, vicreg=sk.train_vicreg, mae=sk.train_mae, jepa=sk.train_jepa)


def evaluate(enc, n_labels=60):
    Z, ZT = sk.embed(enc, X), sk.embed(enc, XT); g = torch.Generator().manual_seed(0)
    idx = torch.cat([torch.nonzero(Y == c).flatten()[torch.randperm(int((Y == c).sum()), generator=g)[:n_labels // 6]] for c in range(6)])
    return dict(probe=sk.linear_probe(Z[idx], Y[idx], ZT, YT), probe_all=sk.linear_probe(Z, Y, ZT, YT), knn=sk.knn_acc(Z, Y, ZT, YT), rank=sk.eff_rank(ZT))


def success(wm, trials=10, tol=.15, seed=0):
    g = np.random.default_rng(seed); ok = []
    for i in range(trials):
        env = sk.Ball(seed + i); env.reset(); goal = np.r_[g.uniform(-.6, .6, 2), 0, 0]
        tr = sk.plan(wm, env, env.obs(goal), seed=i); ok.append(np.linalg.norm(tr[-1] - goal[:2]) < tol)
    return float(np.mean(ok))


if __name__ == "__main__":
    if sys.argv[1] == "ssl":
        enc, h = METHODS[sys.argv[2]](X); r = evaluate(enc)
        print(f"{sys.argv[2]}: {h['seconds']:.0f}초 · 라벨 60개 probe {r['probe']:.0%} · 전체 probe {r['probe_all']:.0%} · kNN {r['knn']:.0%} · 유효 차원 {r['rank']:.1f}")
    elif sys.argv[1] == "world":
        O, A, _ = sk.collect(200); wm = sk.train_world(O, A); Ot, At, St = sk.collect(50, seed=9)
        _, e = sk.rollout_error(wm, Ot, At, St); print(f"{wm['seconds']:.0f}초 · 상상 속 공 위치 오차 1걸음 {e[0]:.3f} · 10걸음 {e[9]:.3f} · 20걸음 {e[-1]:.3f} · 계획 성공 {success(wm):.0%}")
