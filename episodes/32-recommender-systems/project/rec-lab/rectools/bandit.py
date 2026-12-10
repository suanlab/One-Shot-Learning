"""탐색과 활용: 클릭률을 모르는 배너 K개 중 무엇을 보여 줄지 (멀티 암드 밴딧)."""
import numpy as np


def simulate_bandit(policy, p_true, T=5000, seed=0, eps=.1, c=2.0):
    """policy: 'greedy' · 'epsilon' · 'ucb' · 'thompson'. 반환: 시점별 누적 후회."""
    rng = np.random.default_rng(seed)
    K = len(p_true); n = np.zeros(K); s = np.zeros(K)
    regret, best = np.zeros(T), max(p_true)
    for t in range(T):
        if policy == "thompson":
            a = int(np.argmax(rng.beta(s + 1, n - s + 1)))
        elif policy == "ucb":
            a = int(np.argmax(np.where(n > 0, s / np.maximum(n, 1) + np.sqrt(c * np.log(t + 1) / np.maximum(n, 1)), np.inf)))
        elif policy == "epsilon" and rng.random() < eps:
            a = int(rng.integers(K))
        else:
            a = int(np.argmax(np.where(n > 0, s / np.maximum(n, 1), np.inf)))
        r = rng.random() < p_true[a]
        n[a] += 1; s[a] += r
        regret[t] = best - p_true[a]
    return np.cumsum(regret), n
