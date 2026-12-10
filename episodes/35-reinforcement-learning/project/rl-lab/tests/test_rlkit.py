import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worlds import GridWorld
from rlkit import tabular as tb, deep as dp, rlhf as hf


def test_grid_model_is_consistent():
    env = GridWorld("maze", slip=.2)
    for s in range(env.nS):
        for a in range(4):
            assert np.isclose(sum(p for p, *_ in env.P[s][a]), 1.0)
    env = GridWorld("cliff")
    s, r, done = env._move(env.start, 1)                 # 출발에서 오른쪽 = 절벽
    assert s == env.start and r == -100 and not done


def test_value_and_policy_iteration_agree():
    env = GridWorld("maze")
    V1, pi1, _ = tb.value_iteration(env)
    V2, pi2, _ = tb.policy_iteration(env)
    assert np.allclose(V1, V2, atol=1e-3)
    path = tb.greedy_path(env, pi1)
    assert path[-1] == env.goal and len(path) - 1 == 13  # 최단 경로 13걸음


def test_q_learning_hugs_the_cliff_sarsa_does_not():
    env = GridWorld("cliff", max_steps=500)
    Qq, _ = tb.td_control(env, "q", episodes=400)
    Qs, _ = tb.td_control(env, "sarsa", episodes=400)
    assert len(tb.greedy_path(env, Qq)) < len(tb.greedy_path(env, Qs))


def test_ppo_learns_a_bit_and_rlhf_reward_model():
    ac, h = dp.train_ppo(total_steps=8192, n_envs=4)
    assert np.mean(h["ret"][-10:]) > np.mean(h["ret"][:10])
    X, ref = hf.make_answers()
    c, r = hf.human_prefs(X, 300, length_bias=0.0)
    w, _ = hf.train_reward_model(X, c, r)
    assert np.corrcoef(X @ w, X @ hf.TRUE_W)[0, 1] > .95
