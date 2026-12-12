"""월드 모델: 그림 관찰 → 잠재 z, 잠재 동역학 z' = f(z, a), 상상 속에서 계획.
그림 한 장에는 속도가 없으므로, 인코더는 직전 그림과 지금 그림 두 장을 함께 봅니다."""
import time
import numpy as np
import torch
import torch.nn.functional as F

from .data import Ball
from .models import Encoder, Decoder, Dynamics


def collect(episodes=200, T=30, seed=0):
    """무작위 행동으로 공을 굴린 기록 → 관찰 (E, T+1, 1, 16, 16), 행동 (E, T, 2), 상태 (E, T+1, 4)."""
    env, g = Ball(seed), np.random.default_rng(seed + 1); O, A, S = [], [], []
    for _ in range(episodes):
        o = [env.reset()]; s = [env.s.copy()]; a = np.clip(g.normal(0, .7, (T, 2)), -1, 1)
        for t in range(T): o.append(env.step(a[t])); s.append(env.s.copy())
        O.append(torch.stack(o)); A.append(a); S.append(np.array(s))
    return torch.stack(O), torch.tensor(np.array(A), dtype=torch.float32), torch.tensor(np.array(S), dtype=torch.float32)


def pair(O, t):
    """t번째 관찰과 그 직전 관찰을 채널로 쌓음 (t = 0이면 같은 그림 두 장)."""
    return torch.cat([O[:, max(t - 1, 0)], O[:, t]], 1)


def ball_pos(img):
    """그림의 밝기 무게중심 → 공 위치 (x, y)."""
    g = torch.linspace(-1, 1, img.shape[-1]); w = img.clamp(min=0)[:, 0]; w = w / (w.sum((1, 2), keepdim=True) + 1e-8)
    return torch.stack([(w.sum(1) * g).sum(1), (w.sum(2) * g).sum(1)], 1)


def train_world(O, A, d=16, k=5, steps=2000, bs=64, lr=2e-3, frames=2, seed=0):
    """인코더 · 디코더 · 동역학을 함께 학습. k = 몇 걸음 앞까지 잠재로 굴려 맞힐지, frames = 인코더가 보는 그림 수."""
    torch.manual_seed(seed); enc, dec, dyn = Encoder(d, frames), Decoder(d), Dynamics(d)
    ps = [*enc.parameters(), *dec.parameters(), *dyn.parameters()]; opt = torch.optim.Adam(ps, lr=lr)
    E, T = A.shape[:2]; hist, t0 = [], time.time()
    for i in range(steps):
        e = torch.randint(0, E, (bs,)); t = torch.randint(0, T - k + 1, (bs,))
        o = torch.stack([O[e, t + j] for j in range(k + 1)], 1); a = torch.stack([A[e, t + j] for j in range(k)], 1)
        prev = torch.stack([O[e, (t + j - 1).clamp(min=0)] for j in range(k + 1)], 1)
        inp = torch.cat([prev, o], 2) if frames == 2 else o
        z = enc(inp.flatten(0, 1)).view(bs, k + 1, d)
        loss = F.mse_loss(dec(z.flatten(0, 1)), o.flatten(0, 1)) * 10
        zp = z[:, 0]
        for j in range(k):
            zp = dyn(zp, a[:, j])
            loss = loss + F.mse_loss(zp, z[:, j + 1].detach()) + F.mse_loss(dec(zp), o[:, j + 1]) * 10 / k
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(float(loss.detach()))
    return dict(enc=enc, dec=dec, dyn=dyn, frames=frames, loss=hist, seconds=time.time() - t0)


@torch.no_grad()
def rollout_error(wm, O, A, S, H=20):
    """첫 관찰만 보고 H걸음을 상상 → 걸음마다 (그림 오차, 공 위치 오차)."""
    z = wm["enc"](pair(O, 0) if wm["frames"] == 2 else O[:, 0]); img, pos = [], []
    for t in range(H):
        z = wm["dyn"](z, A[:, t]); x = wm["dec"](z)
        img.append(float(F.mse_loss(x, O[:, t + 1]))); pos.append(float((ball_pos(x) - S[:, t + 1, :2]).norm(dim=1).mean()))
    return np.array(img), np.array(pos)


@torch.no_grad()
def plan(wm, env, goal_obs, steps=30, H=8, n=256, iters=3, elite=32, seed=0):
    """CEM: 잠재 공간에서 행동 열을 뽑아 굴려 보고, 목표 잠재에 가까운 것으로 좁혀 첫 행동만 실행."""
    g = torch.Generator().manual_seed(seed); f2 = wm["frames"] == 2
    zg = wm["enc"](torch.cat([goal_obs, goal_obs])[None] if f2 else goal_obs[None]); traj = [env.s[:2].copy()]; prev = env.obs()
    for _ in range(steps):
        cur = env.obs(); z0 = wm["enc"](torch.cat([prev, cur])[None] if f2 else cur[None]); prev = cur; mu, sd = torch.zeros(H, 2), torch.ones(H, 2) * .8
        for _ in range(iters):
            a = (mu + sd * torch.randn(n, H, 2, generator=g)).clamp(-1, 1); z = z0.repeat(n, 1); cost = 0
            for t in range(H):
                z = wm["dyn"](z, a[:, t]); cost = cost + ((z - zg) ** 2).sum(-1) * (t + 1) / H
            el = a[cost.topk(elite, largest=False).indices]; mu, sd = el.mean(0), el.std(0) + .05
        env.step(mu[0].numpy()); traj.append(env.s[:2].copy())
    return np.array(traj)
