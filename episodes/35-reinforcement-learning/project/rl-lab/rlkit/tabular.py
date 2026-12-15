"""표 방식 강화 학습: 정책 평가 · 가치 반복 · 정책 반복 · Monte Carlo · TD(0) · SARSA · Q-러닝."""
import numpy as np


def policy_evaluation(env, pi, gamma=.95, tol=1e-6, max_iter=1000):
    """정책 pi (nS, nA 확률)의 가치 V를 Bellman 기대 방정식으로 반복 계산."""
    V = np.zeros(env.nS)
    for it in range(max_iter):
        V_new = np.array([sum(pi[s, a] * sum(p * (r + gamma * V[ns] * (not d)) for p, ns, r, d in env.P[s][a])
                              for a in range(env.nA)) for s in range(env.nS)])
        if np.max(np.abs(V_new - V)) < tol:
            return V_new, it + 1
        V = V_new
    return V, max_iter


def q_from_v(env, V, gamma=.95):
    return np.array([[sum(p * (r + gamma * V[ns] * (not d)) for p, ns, r, d in env.P[s][a]) for a in range(env.nA)] for s in range(env.nS)])


def value_iteration(env, gamma=.95, tol=1e-6, max_iter=1000, keep=()):
    """Bellman 최적 방정식: V(s) ← max_a Σ p (r + γ V(s'))."""
    V = np.zeros(env.nS)
    snaps, deltas = {}, []
    for it in range(max_iter):
        Q = q_from_v(env, V, gamma)
        V_new = Q.max(1)
        deltas.append(float(np.max(np.abs(V_new - V))))
        if it in keep: snaps[it] = V_new.copy()
        V = V_new
        if deltas[-1] < tol: break
    pi = np.eye(env.nA)[q_from_v(env, V, gamma).argmax(1)]
    return V, pi, dict(iters=it + 1, deltas=deltas, snaps=snaps)


def policy_iteration(env, gamma=.95, max_iter=50):
    pi = np.full((env.nS, env.nA), 1 / env.nA)
    hist = []
    for it in range(max_iter):
        V, _ = policy_evaluation(env, pi, gamma)
        new = np.eye(env.nA)[q_from_v(env, V, gamma).argmax(1)]
        hist.append(V[env.start])
        if np.array_equal(new, pi): break
        pi = new
    return V, pi, dict(iters=it + 1, v_start=hist)


def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps: return int(rng.integers(Q.shape[1]))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))


def run_episode(env, policy, max_steps=200):
    s, traj = env.reset(), []
    for _ in range(max_steps):
        a = policy(s)
        ns, r, done, trunc = env.step(a)
        traj.append((s, a, r))
        s = ns
        if done or trunc: break
    return traj, s


def mc_prediction(env, policy, episodes=500, gamma=.95):
    """Monte Carlo: 에피소드가 끝난 뒤 실제 수익 G로 평균 (첫 방문)."""
    V, N, errs = np.zeros(env.nS), np.zeros(env.nS), []
    for _ in range(episodes):
        traj, _ = run_episode(env, policy)
        G, first = 0.0, {}
        for t in range(len(traj) - 1, -1, -1):
            s, a, r = traj[t]
            G = r + gamma * G
            first[s] = G
        for s, G in first.items():
            N[s] += 1; V[s] += (G - V[s]) / N[s]
        errs.append(V.copy())
    return V, errs


def td0_prediction(env, policy, episodes=500, gamma=.95, alpha=.1):
    """TD(0): 한 걸음마다 r + γ V(s')로 고침 (부트스트래핑)."""
    V, errs = np.zeros(env.nS), []
    for _ in range(episodes):
        s = env.reset()
        for _ in range(200):
            a = policy(s)
            ns, r, done, trunc = env.step(a)
            V[s] += alpha * (r + gamma * V[ns] * (not done) - V[s])
            s = ns
            if done or trunc: break
        errs.append(V.copy())
    return V, errs


def td_control(env, method="q", episodes=500, gamma=1.0, alpha=.5, eps=.1, seed=0):
    """SARSA(on-policy: 실제로 할 다음 행동) 또는 Q-러닝(off-policy: 가장 좋은 다음 행동)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.nS, env.nA))
    returns, lengths = [], []
    for _ in range(episodes):
        s = env.reset(); a = eps_greedy(Q, s, eps, rng); G = 0
        for t in range(env.max_steps):
            ns, r, done, trunc = env.step(a)
            G += r
            na = eps_greedy(Q, ns, eps, rng)
            target = r if done else r + gamma * (Q[ns].max() if method == "q" else Q[ns, na])
            Q[s, a] += alpha * (target - Q[s, a])
            s, a = ns, na
            if done or trunc: break
        returns.append(G); lengths.append(t + 1)
    return Q, dict(returns=np.array(returns), lengths=np.array(lengths))


def greedy_path(env, Q_or_pi, max_steps=60):
    """탐색 없이 가장 좋은 행동만 따라간 경로."""
    s, path = env.reset(), [env.start]
    for _ in range(max_steps):
        q = Q_or_pi[s]
        s, r, done = env._move(s, int(np.argmax(q)))
        path.append(s)
        if done: break
    return path
