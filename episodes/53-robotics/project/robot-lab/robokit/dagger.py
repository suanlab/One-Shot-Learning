"""DAgger: 정책이 직접 가 본 상태에서 전문가에게 정답 행동을 물어 데이터에 더하기."""
import torch

from .env import T_MAX
from .expert import act
from .policy import BC, fit_bc


def collect(env, pi, n, seed):
    """정책으로 굴리며 방문한 관측을 모으고 전문가 행동으로 라벨링."""
    o = env.reset(n, seed); O, A = [], []
    for t in range(T_MAX):
        O.append(o.clone()); A.append(act(env, o)); o = env.step(pi.act(o))
        if env.done.all(): break
    return torch.cat(O), torch.cat(A)


def dagger(env, O, A, rounds=4, n=20, steps=2000, seed=0):
    pis = []; pi = fit_bc(BC(), O, A, steps=steps, seed=seed); pis.append(pi)
    for r in range(rounds):
        O2, A2 = collect(env, pi, n, seed=1000 + r); O, A = torch.cat([O, O2]), torch.cat([A, A2])
        pi = fit_bc(BC(), O, A, steps=steps, seed=seed); pis.append(pi)
    return pis, len(O)
