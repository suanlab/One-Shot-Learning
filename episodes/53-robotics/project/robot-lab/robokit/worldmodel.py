"""월드 모델로 계획: 무작위로 움직여 본 데이터로 (위치, 행동) → 다음 위치를 배우고, CEM으로 몇 걸음 앞을 계획 (#46)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import Env, SPEED, R_OBS, T_MAX, clip


class Dynamics(nn.Module):
    def __init__(self, d=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))

    def forward(self, pos, a):
        return pos + a + self.net(torch.cat([pos, a * 10], 1)) * 0.1     # 행동 + 배운 보정(물살)


def explore(env, n=200, steps=30, seed=0):
    g = torch.Generator().manual_seed(seed); env.reset(n, seed); S, A, S2 = [], [], []
    env.pos = 2.2 * torch.rand(n, 2, generator=g) - 1.1                    # 판 전체에서 고르게 출발
    for t in range(steps):
        a = clip(torch.randn(n, 2, generator=g) * SPEED); s = env.pos.clone(); env.pos = (env.pos + a + env.flow(env.pos)).clamp(-1.2, 1.2)
        S.append(s); A.append(a); S2.append(env.pos.clone())
    return torch.cat(S), torch.cat(A), torch.cat(S2)


def fit(m, S, A, S2, steps=3000, bs=256, lr=1e-3, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr); g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(len(S), (bs,), generator=g); loss = F.mse_loss(m(S[i], A[i]), S2[i]) * 100
        opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def cem_policy(m, obstacle=True, H=8, pop=128, iters=4, elite=12, seed=0):
    """CEM: 행동열 pop개를 뽑아 월드 모델로 굴려 보고, 비용이 낮은 elite개로 분포를 좁힘."""
    g = torch.Generator().manual_seed(seed)

    def policy(obs, t):
        n = len(obs); pos0, goal = obs[:, :2], obs[:, 2:]; mu = clip(goal - pos0)[:, None].repeat(1, H, 1); sd = torch.full((n, H, 2), SPEED)
        for _ in range(iters):
            acts = mu[:, None] + sd[:, None] * torch.randn(n, pop, H, 2, generator=g)
            nrm = acts.norm(dim=-1, keepdim=True).clamp(min=1e-8); acts = acts * torch.clamp(SPEED / nrm, max=1.0)
            p = pos0[:, None].expand(n, pop, 2).reshape(-1, 2); cost = torch.zeros(n * pop)
            for h in range(H):
                p = m(p, acts[:, :, h].reshape(-1, 2))
                if obstacle: cost += 10 * F.relu(R_OBS + 0.05 - p.norm(dim=1))
                cost += (p - goal[:, None].expand(n, pop, 2).reshape(-1, 2)).norm(dim=1) / H      # 가는 내내 목표에 가깝게
            cost = cost.view(n, pop); idx = cost.topk(elite, largest=False).indices
            el = acts.gather(1, idx[:, :, None, None].expand(n, elite, H, 2)); mu, sd = el.mean(1), el.std(1) + 1e-3
        return mu[:, 0]
    return policy
