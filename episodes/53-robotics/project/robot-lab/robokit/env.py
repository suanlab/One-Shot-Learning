"""평면 위 점 로봇: 출발 → 목표. 물살(위치에 따라 흐르는 흐름)과 원형 장애물을 켤 수 있음. 여러 판을 한꺼번에 굴림."""
import math
import torch

SPEED, T_MAX, R_OBS, GOAL_TOL = 0.1, 40, 0.35, 0.08


class Env:
    def __init__(self, obstacle=False, current=0.0, push=0.0, seed=0):
        self.obstacle, self.current, self.push = obstacle, current, push; self.g = torch.Generator().manual_seed(seed + 12345)

    def reset(self, n, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.pos = torch.stack([-0.8 + 0.1 * (2 * torch.rand(n, generator=g) - 1), 0.3 * (2 * torch.rand(n, generator=g) - 1)], 1)
        self.goal = torch.stack([0.8 + 0.1 * (2 * torch.rand(n, generator=g) - 1), 0.3 * (2 * torch.rand(n, generator=g) - 1)], 1)
        self.hit = torch.zeros(n, dtype=torch.bool); self.done = torch.zeros(n, dtype=torch.bool); self.t = 0
        return self.obs()

    def obs(self):
        return torch.cat([self.pos, self.goal], 1)

    def flow(self, pos):
        """물살: x에 따라 위아래로 흐름."""
        return torch.stack([torch.zeros(len(pos)), self.current * torch.sin(3 * pos[:, 0] + 1)], 1)

    def step(self, a):
        a = clip(a); live = ~self.done
        kick = self.push * torch.randn(len(a), 2, generator=self.g) if self.push else 0.0      # 무작위로 밀림
        self.pos = torch.where(live[:, None], (self.pos + a + self.flow(self.pos) + kick).clamp(-1.2, 1.2), self.pos)
        if self.obstacle: self.hit |= self.pos.norm(dim=1) < R_OBS
        self.done |= (self.pos - self.goal).norm(dim=1) < GOAL_TOL; self.t += 1
        return self.obs()

    def success(self):
        return self.done & ~self.hit


def clip(a):
    n = a.norm(dim=1, keepdim=True).clamp(min=1e-8); return a * torch.clamp(SPEED / n, max=1.0)


def rollout(env, policy, n, seed=0, record=False, k_exec=None):
    """policy(obs, t) → 행동 (n, 2) 또는 행동 덩어리 (n, H, 2) (앞에서 k_exec개만 실행하고 다시 물음)."""
    o = env.reset(n, seed); path = [env.pos.clone()]; plan, k = None, 0
    for t in range(T_MAX):
        if plan is None or k >= plan.shape[1]:
            out = policy(o, t); plan = out[:, None] if out.dim() == 2 else out[:, :k_exec] if k_exec else out; k = 0
        o = env.step(plan[:, k]); k += 1
        if record: path.append(env.pos.clone())
        if env.done.all(): break
    return (env.success(), torch.stack(path, 1)) if record else env.success()
