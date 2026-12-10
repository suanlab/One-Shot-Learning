"""rl-lab: 격자 세계와 카트폴로 강화 학습 실습.

    uv run main.py grid             # 미로를 가치 반복으로 풀어 화살표 지도 출력
    uv run main.py train            # 카트폴을 PPO로 학습 → out/ppo.pt (CPU 30초 안팎)
    uv run main.py evaluate         # 무작위 · 학습한 정책: 10판 평균 점수 (최대 500)
    uv run main.py play 3           # 3번째 판을 실행해 막대 각도 · 수레 위치를 out/play.png로
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from worlds import GridWorld, ARROWS
from rlkit import tabular as tb, deep as dp

OUT = Path(__file__).parent / "out"


def grid(layout="maze", slip=0.0):
    env = GridWorld(layout, slip=float(slip))
    V, pi, h = tb.value_iteration(env)
    print(f"가치 반복 {h['iters']}번에 수렴 · 출발점의 가치 {V[env.start]:.2f} (미끄러짐 {float(slip):.0%})")
    path = set(tb.greedy_path(env, pi))
    for r in range(env.H):
        row = ""
        for c in range(env.W):
            s = r * env.W + c
            ch = env.cell(s)
            row += {"#": "■", "G": "◎", "C": "▒"}.get(ch, ARROWS[int(pi[s].argmax())] if s in path else "·") + " "
        print(row)
    return V, pi


def train(steps=60000):
    OUT.mkdir(exist_ok=True)
    ac, h = dp.train_ppo(int(steps))
    torch.save(ac.state_dict(), OUT / "ppo.pt")
    print(f"PPO {int(steps):,}걸음 · {h['seconds']:.0f}초 · 마지막 20판 평균 {np.mean(h['ret'][-20:]):.0f}점 → {OUT / 'ppo.pt'}")
    return ac


def _load():
    ac = dp.ActorCritic(4, 2)
    ac.load_state_dict(torch.load(OUT / "ppo.pt", weights_only=True))
    return ac.eval()


def _actor(ac):
    return lambda s: int(ac.pi(torch.as_tensor(s, dtype=torch.float32)).argmax())


def evaluate(episodes=10):
    ac = _load()
    rnd = np.random.default_rng(0)
    res = {"무작위": dp.evaluate(lambda s: int(rnd.integers(2)), episodes=int(episodes)),
           "PPO": dp.evaluate(_actor(ac), episodes=int(episodes))}
    for k, v in res.items():
        print(f"{k:4s} 평균 {v.mean():6.1f}점 · 최소 {v.min():.0f} · 최대 {v.max():.0f} (최대 500)")
    return res


def play(episode=0):
    OUT.mkdir(exist_ok=True)
    scores, states = dp.evaluate(_actor(_load()), episodes=1, seed=100 + int(episode), record=True)
    S = states[0]
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    axes[0].plot(np.degrees(S[:, 2]), color="#427EF0"); axes[0].axhline(12, ls="--", color="#EF4444"); axes[0].axhline(-12, ls="--", color="#EF4444")
    axes[0].set_ylabel("막대 각도 (도)")
    axes[1].plot(S[:, 0], color="#6D319E"); axes[1].axhline(2.4, ls="--", color="#EF4444"); axes[1].axhline(-2.4, ls="--", color="#EF4444")
    axes[1].set_ylabel("수레 위치"); axes[1].set_xlabel("걸음")
    plt.tight_layout(); plt.savefig(OUT / "play.png", dpi=100); plt.close()
    print(f"{scores[0]:.0f}걸음 버팀 · 막대 각도 최대 {np.degrees(np.abs(S[:, 2])).max():.1f}도 (한계 12도) → {OUT / 'play.png'}")
    return S


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["evaluate"]
    {"grid": grid, "train": train, "evaluate": evaluate, "play": play}[cmd](*args)
