"""science-lab: 지어낸 과학 데이터로 AI for Science (CPU 몇 분).

    uv run main.py particles   # 입자 에너지: 좌표 MLP vs 거리 기반 불변 모델 (회전해도 같은가)
    uv run main.py operator    # 버거스 방정식: FNO vs CNN, 격자 64로 학습 → 128 · 256에서 시험
    uv run main.py surrogate   # 포물선 시뮬레이터의 대리 모델과 목표 거리에 맞는 각도 설계
    uv run main.py pinn        # 감쇠 진동을 데이터 없이 방정식만으로 풀기
"""
import sys
import time
import torch

import sciml as sm

torch.set_num_threads(2)


def particles():
    P = sm.particles; X, E = P.make(4000, seed=0); XT, ET = P.make(1000, seed=1); R = P.random_rotate(XT, seed=5)
    for name, m in [("좌표 MLP", sm.geo.CoordMLP()), ("거리 기반 PairNet", sm.geo.PairNet())]:
        sm.geo.fit_energy(m, X, E)
        with torch.no_grad(): mae, rot = (m(XT) - ET).abs().mean(), (m(R) - m(XT)).abs().mean()
        print(f"{name:14s} 에너지 오차 {mae:.3f} · 회전 전후 예측 차이 {rot:.3f}")


def operator():
    B = sm.burgers; u0, uT = B.make(1200, 64, seed=0, solve_nx=128)
    tests = {n: B.make(200, n, seed=9, solve_nx=max(n, 128)) for n in (64, 128, 256)}
    for name, m in [("FNO", sm.neuralop.FNO()), ("CNN", sm.neuralop.CNN())]:
        sm.neuralop.fit(m, torch.tensor(u0[:1000]), torch.tensor(uT[:1000]))
        with torch.no_grad(): r = {n: sm.neuralop.rel_err(m(torch.tensor(a)), torch.tensor(b)) for n, (a, b) in tests.items()}
        print(f"{name}: 상대 오차", " · ".join(f"격자 {n}: {v:.1%}" for n, v in r.items()))


def surrogate():
    J = sm.projectile; P = J.sample(3000, seed=0); t = time.time(); y = J.simulate(**P); ts = time.time() - t
    m = J.fit_surrogate(J.surrogate(), {k: v[:2500] for k, v in P.items()}, y[:2500]); Pt = {k: v[2500:] for k, v in P.items()}
    t = time.time(); pr = J.predict(m, Pt); tm = time.time() - t
    print(f"대리 모델 오차 {(pr - y[2500:]).abs().mean():.2f} m · 시뮬레이터 {ts / 3000 * 1e3:.3f} ms/개 · 대리 모델 {tm / 500 * 1e3:.4f} ms/개")
    tgt = torch.tensor([30.0, 50.0, 70.0]); v0 = torch.full((3,), 30.0); dr = torch.full((3,), 0.02); ang = J.design(m, tgt, v0, dr)
    print("목표 거리", tgt.tolist(), "→ 각도", [round(a, 1) for a in ang.tolist()], "→ 실제 거리", [round(r, 1) for r in J.simulate(v0, ang, dr).tolist()])


def pinn():
    m = sm.pinn.Net(); sm.pinn.train_pinn(m, steps=3000); t = torch.linspace(0, 3, 300)
    with torch.no_grad(): print(f"PINN 최대 오차 {(m(t) - sm.pinn.exact(t)).abs().max():.3f} (진폭 1)")


if __name__ == "__main__":
    {"particles": particles, "operator": operator, "surrogate": surrogate, "pinn": pinn}[sys.argv[1] if len(sys.argv) > 1 else "particles"]()
