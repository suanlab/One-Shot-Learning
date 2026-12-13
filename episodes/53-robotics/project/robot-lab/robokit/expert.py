"""전문가(시범): 목표로 곧장 · 물살은 보정 · 장애물은 위나 아래로 돌아감."""
import torch

from .env import SPEED, R_OBS, clip


def act(env, obs, side=None):
    """side: (n,) +1이면 위로, −1이면 아래로 돌아감 (장애물이 있을 때)."""
    pos, goal = obs[:, :2], obs[:, 2:]; target = goal.clone()
    if env.obstacle and side is not None:
        way = torch.stack([torch.zeros(len(pos)), side * (R_OBS + 0.22)], 1)
        before = pos[:, 0] < 0.0; target = torch.where(before[:, None], way, goal)
    a = clip(target - pos) - env.flow(pos)                             # 물살만큼 미리 거슬러 감
    return clip(a)


def demos(env, n_eps, seed=0, noise=0.0, both_sides=True, H=1):
    """시범 판 n_eps개 → (관측, 행동) 또는 (관측, 앞으로 H개 행동) 데이터. 실패한 시범은 버림."""
    g = torch.Generator().manual_seed(seed + 7); o = env.reset(n_eps, seed)
    side = (torch.randint(0, 2, (n_eps,), generator=g) * 2 - 1).float() if both_sides else torch.ones(n_eps)
    O, A, D = [], [], []
    for t in range(60):
        a = act(env, o, side) + noise * torch.randn(n_eps, 2, generator=g)
        O.append(o.clone()); A.append(clip(a)); D.append(env.done.clone()); o = env.step(a)
    O, A, D = torch.stack(O, 1), torch.stack(A, 1), torch.stack(D, 1)         # (판, 시간, ·)
    ok = env.success(); O, A, D = O[ok], A[ok], D[ok]
    T = O.shape[1]; idx = (torch.arange(T)[:, None] + torch.arange(H)[None]).clamp(max=T - 1)
    keep = ~D                                                               # 목표에 닿기 전의 걸음만
    if H == 1: return O[keep], A[keep], side[ok]
    return O[keep], A[:, idx][keep], side[ok]
