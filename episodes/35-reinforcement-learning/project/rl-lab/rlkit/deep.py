"""심층 강화 학습: DQN · REINFORCE · PPO (카트폴처럼 상태는 연속, 행동은 몇 개인 환경)."""
import copy
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import gymnasium as gym


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def mlp(d_in, d_out, h=64):
    return nn.Sequential(nn.Linear(d_in, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, d_out))


def make_env(name="CartPole-v1", seed=0):
    env = gym.make(name)
    env.reset(seed=seed); env.action_space.seed(seed)
    return env


@torch.no_grad()
def evaluate(act, name="CartPole-v1", episodes=10, seed=100, record=False):
    """탐색 없이 정책대로 → 에피소드마다 총보상 (기록하면 상태도)."""
    env, scores, states = gym.make(name), [], []
    for i in range(episodes):
        s, _ = env.reset(seed=seed + i); total, traj = 0.0, [s]
        while True:
            s, r, term, trunc, _ = env.step(act(s))
            total += r; traj.append(s)
            if term or trunc: break
        scores.append(total); states.append(np.array(traj))
    return (np.array(scores), states) if record else np.array(scores)


def greedy_actor(net):
    return lambda s: int(net(torch.as_tensor(s, dtype=torch.float32)).argmax())


# ---------------------------------------------------------------- DQN
class Replay:
    def __init__(self, cap, d):
        self.s, self.a, self.r = np.zeros((cap, d), np.float32), np.zeros(cap, np.int64), np.zeros(cap, np.float32)
        self.ns, self.done = np.zeros((cap, d), np.float32), np.zeros(cap, np.float32)
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, s, a, r, ns, done):
        self.s[self.i], self.a[self.i], self.r[self.i], self.ns[self.i], self.done[self.i] = s, a, r, ns, done
        self.i = (self.i + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, bs, rng):
        j = rng.integers(0, self.n, bs)
        return [torch.as_tensor(x[j]) for x in (self.s, self.a, self.r, self.ns, self.done)]


def train_dqn(steps=30000, name="CartPole-v1", lr=1e-3, gamma=.99, bs=64, buffer=20000, start=1000, target_every=250,
              eps_end=.05, eps_frac=.2, double=True, use_replay=True, use_target=True, eval_every=2500, seed=0):
    """eval_every마다 탐색 없이 5판 평가해 가장 좋았던 가중치를 남김 (DQN은 학습 중 성능이 출렁임)."""
    set_seed(seed); rng = np.random.default_rng(seed)
    env = make_env(name, seed)
    d, nA = env.observation_space.shape[0], env.action_space.n
    q = mlp(d, nA, 128); tgt = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    rb = Replay(buffer if use_replay else bs, d)
    s, _ = env.reset(seed=seed)
    ep_ret, hist, t0 = 0.0, dict(step=[], ret=[], loss=[], eval_step=[], eval=[]), time.time()
    best, best_state = -1, None
    for t in range(1, steps + 1):
        eps = max(eps_end, 1 - t / (eps_frac * steps) * (1 - eps_end))
        a = env.action_space.sample() if rng.random() < eps else int(q(torch.as_tensor(s)).argmax())
        ns, r, term, trunc, _ = env.step(a)
        rb.add(s, a, r, ns, float(term)); ep_ret += r; s = ns
        if term or trunc:
            hist["step"].append(t); hist["ret"].append(ep_ret); ep_ret = 0.0; s, _ = env.reset()
        if t >= (start if use_replay else bs):
            S, A, R, NS, Dn = rb.sample(bs, rng) if use_replay else rb.sample(bs, rng)
            with torch.no_grad():
                tq = tgt if use_target else q
                if double:
                    na = q(NS).argmax(1, keepdim=True)
                    nq = tq(NS).gather(1, na).squeeze(1)
                else:
                    nq = tq(NS).max(1).values
                y = R + gamma * (1 - Dn) * nq
            loss = F.smooth_l1_loss(q(S).gather(1, A[:, None]).squeeze(1), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10); opt.step()
            if t % 100 == 0: hist["loss"].append(loss.item())
            if use_target and t % target_every == 0: tgt.load_state_dict(q.state_dict())
        if eval_every and t % eval_every == 0:
            sc = evaluate(greedy_actor(q), name, episodes=5, seed=1000 + t).mean()
            hist["eval_step"].append(t); hist["eval"].append(sc)
            if sc >= best: best, best_state = sc, copy.deepcopy(q.state_dict())
    if best_state is not None: q.load_state_dict(best_state)
    hist["seconds"] = time.time() - t0
    return q, hist


# ---------------------------------------------------------------- 정책 경사: REINFORCE
def train_reinforce(episodes=600, name="CartPole-v1", lr=3e-3, gamma=.99, baseline=True, seed=0):
    set_seed(seed)
    env = make_env(name, seed)
    d, nA = env.observation_space.shape[0], env.action_space.n
    pi = mlp(d, nA); v = mlp(d, 1)
    opt = torch.optim.Adam(list(pi.parameters()) + list(v.parameters()), lr=lr)
    hist, t0, step = dict(step=[], ret=[], grad_var=[]), time.time(), 0
    for ep in range(episodes):
        s, _ = env.reset(); S, A, R = [], [], []
        while True:
            a = int(torch.distributions.Categorical(logits=pi(torch.as_tensor(s))).sample())
            ns, r, term, trunc, _ = env.step(a)
            S.append(s); A.append(a); R.append(r); s = ns; step += 1
            if term or trunc: break
        G, ret = 0.0, []
        for r in reversed(R):
            G = r + gamma * G; ret.append(G)
        ret = torch.as_tensor(ret[::-1], dtype=torch.float32)
        S = torch.as_tensor(np.array(S)); A = torch.as_tensor(A)
        logp = torch.distributions.Categorical(logits=pi(S)).log_prob(A)
        if baseline:
            vs = v(S).squeeze(1)
            adv = ret - vs.detach()
            loss = -(logp * adv).mean() + F.mse_loss(vs, ret)
        else:
            loss = -(logp * ret).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        hist["step"].append(step); hist["ret"].append(sum(R))
    hist["seconds"] = time.time() - t0
    return pi, hist


# ---------------------------------------------------------------- PPO (Actor-Critic · 자르기)
class ActorCritic(nn.Module):
    def __init__(self, d, nA, h=64):
        super().__init__()
        self.pi, self.v = mlp(d, nA, h), mlp(d, 1, h)

    def dist(self, s):
        return torch.distributions.Categorical(logits=self.pi(s))


def train_ppo(total_steps=60000, name="CartPole-v1", n_envs=8, n_steps=128, epochs=4, mb=256, lr=2.5e-3, gamma=.99, lam=.95,
              clip=.2, ent=.01, seed=0):
    set_seed(seed)
    envs = gym.vector.SyncVectorEnv([lambda i=i: gym.make(name) for i in range(n_envs)])
    s, _ = envs.reset(seed=seed)
    d, nA = envs.single_observation_space.shape[0], envs.single_action_space.n
    ac = ActorCritic(d, nA)
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    hist, t0 = dict(step=[], ret=[], clipfrac=[], kl=[]), time.time()
    ep_ret, step = np.zeros(n_envs), 0
    n_iter = total_steps // (n_envs * n_steps)
    for it in range(n_iter):
        for g in opt.param_groups: g["lr"] = lr * (1 - it / n_iter)
        S, A, LP, R, D, V = [], [], [], [], [], []
        for _ in range(n_steps):
            st = torch.as_tensor(s, dtype=torch.float32)
            with torch.no_grad():
                dist = ac.dist(st); a = dist.sample(); v = ac.v(st).squeeze(1)
            ns, r, term, trunc, _ = envs.step(a.numpy())
            S.append(st); A.append(a); LP.append(dist.log_prob(a)); V.append(v)
            R.append(torch.as_tensor(r, dtype=torch.float32)); D.append(torch.as_tensor(term | trunc, dtype=torch.float32))
            ep_ret += r; step += n_envs
            for i in np.flatnonzero(term | trunc):
                hist["step"].append(step); hist["ret"].append(ep_ret[i]); ep_ret[i] = 0
            s = ns
        with torch.no_grad():
            nv = ac.v(torch.as_tensor(s, dtype=torch.float32)).squeeze(1)
        adv, gae = torch.zeros(n_steps, n_envs), torch.zeros(n_envs)
        for t in reversed(range(n_steps)):
            nxt = nv if t == n_steps - 1 else V[t + 1]
            delta = R[t] + gamma * nxt * (1 - D[t]) - V[t]
            gae = delta + gamma * lam * (1 - D[t]) * gae
            adv[t] = gae
        ret = adv + torch.stack(V)
        S, A, LP = torch.stack(S).reshape(-1, d), torch.stack(A).reshape(-1), torch.stack(LP).reshape(-1)
        adv, ret = adv.reshape(-1), ret.reshape(-1)
        cf, kl = [], []
        for _ in range(epochs):
            for j in torch.randperm(len(S)).split(mb):
                dist = ac.dist(S[j]); lp = dist.log_prob(A[j]); ratio = (lp - LP[j]).exp()
                a_ = (adv[j] - adv[j].mean()) / (adv[j].std() + 1e-8)
                l_pi = -torch.min(ratio * a_, ratio.clamp(1 - clip, 1 + clip) * a_).mean()
                l_v = F.mse_loss(ac.v(S[j]).squeeze(1), ret[j])
                loss = l_pi + .5 * l_v - ent * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), .5); opt.step()
                cf.append(((ratio - 1).abs() > clip).float().mean().item()); kl.append((LP[j] - lp).mean().item())
        hist["clipfrac"].append(np.mean(cf)); hist["kl"].append(np.mean(kl))
    hist["seconds"] = time.time() - t0
    return ac, hist
