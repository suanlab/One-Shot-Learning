"""robot-lab: 평면 위 점 로봇으로 배우는 로봇 · 체화 AI (CPU 1 ~ 2분씩).

    uv run main.py dagger      # 물살 · 밀림이 있는 판: 시범 3판으로 행동 복제 → DAgger로 고치기
    uv run main.py diffusion   # 장애물을 위 · 아래로 돌아가는 두 갈래 시범: 평균 제곱 오차 BC vs 확산 정책
    uv run main.py vla         # 그림 + 지시문(「빨간 목표로 가」)으로 움직이기
    uv run main.py plan        # 월드 모델을 배우고 CEM으로 계획하기
"""
import sys
import torch

import robokit as rk

torch.set_num_threads(2)


def dagger():
    env = rk.Env(current=0.06, push=0.02); O, A, _ = rk.expert.demos(rk.Env(current=0.06), 3, seed=0)
    pis, n = rk.dagger.dagger(env, O, A, rounds=3, n=20, steps=1500)
    print("DAgger 회차별 성공률:", " → ".join(f"{rk.rollout(env, p.act, 300, seed=5).float().mean():.0%}" for p in pis), f"(데이터 {n:,}개)")


def diffusion():
    env = rk.Env(obstacle=True); O, A, _ = rk.expert.demos(env, 300, seed=0, noise=0.01); O8, A8, _ = rk.expert.demos(env, 300, seed=0, noise=0.01, H=8)
    for name, pi, kw in [("BC (평균 제곱 오차)", rk.fit_bc(rk.BC(), O, A), {}), ("확산 정책 (8걸음 덩어리)", rk.fit_diffusion(rk.Diffusion(H=8), O8, A8, steps=10000), dict(k_exec=4))]:
        s = rk.rollout(env, pi.act, 300, seed=5, **kw); print(f"{name:16s} 성공 {s.float().mean():.0%} · 충돌 {env.hit.float().mean():.0%}")


def vla():
    I, Tk, A = rk.vla.demos(300)
    for ut in (True, False):
        r = rk.vla.evaluate(rk.vla.fit(rk.vla.VLA(use_text=ut), I, Tk, A)); print(f"지시문 {'봄' if ut else '안 봄'}: 지시한 목표 {r['success']:.0%} · 다른 목표 {r['wrong']:.0%}")


def plan():
    env = rk.Env(obstacle=True, current=0.05); dyn = rk.worldmodel.fit(rk.worldmodel.Dynamics(), *rk.worldmodel.explore(env, 300, 30))
    s = rk.rollout(env, rk.worldmodel.cem_policy(dyn), 100, seed=5); print(f"월드 모델 + CEM: 성공 {s.float().mean():.0%} · 충돌 {env.hit.float().mean():.0%}")


if __name__ == "__main__":
    {"dagger": dagger, "diffusion": diffusion, "vla": vla, "plan": plan}[sys.argv[1] if len(sys.argv) > 1 else "dagger"]()
