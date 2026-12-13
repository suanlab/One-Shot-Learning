"""대리 모델 예제: 공기 저항이 있는 포물선 운동 시뮬레이터 (작은 시간 간격으로 적분 → 느림)."""
import math
import torch


def simulate(v0, angle, drag, dt=1e-3, g=9.81):
    """v0 (m/s), angle (도), drag (1/m) 텐서 (B,) → 날아간 거리 (B,). 땅에 닿을 때까지 오일러 적분."""
    th = angle * math.pi / 180; vx, vy = v0 * torch.cos(th), v0 * torch.sin(th)
    x = torch.zeros_like(v0); y = torch.zeros_like(v0); land = torch.full_like(v0, float("nan")); alive = torch.ones_like(v0, dtype=torch.bool)
    for _ in range(int(20 / dt)):
        v = torch.sqrt(vx ** 2 + vy ** 2); ax, ay = -drag * v * vx, -g - drag * v * vy
        xn, yn = x + vx * dt, y + vy * dt
        hit = alive & (yn < 0)
        if hit.any():
            frac = y[hit] / (y[hit] - yn[hit]); land[hit] = x[hit] + frac * (xn[hit] - x[hit]); alive &= ~hit
        x, y, vx, vy = xn, yn, vx + ax * dt, vy + ay * dt
        if not alive.any(): break
    return land


RANGES = dict(v0=(10.0, 40.0), angle=(10.0, 80.0), drag=(0.0, 0.05))


def sample(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: lo + (hi - lo) * torch.rand(n, generator=g) for k, (lo, hi) in RANGES.items()}


def normalize(p):
    return torch.stack([(p[k] - lo) / (hi - lo) for k, (lo, hi) in RANGES.items()], 1)


def surrogate(d=128):
    return torch.nn.Sequential(torch.nn.Linear(3, d), torch.nn.SiLU(), torch.nn.Linear(d, d), torch.nn.SiLU(), torch.nn.Linear(d, 1))


def fit_surrogate(m, P, y, steps=3000, bs=128, lr=1e-3, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr); X = normalize(P); sc = float(y.max()); g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(len(X), (bs,), generator=g); loss = torch.nn.functional.mse_loss(m(X[i])[:, 0], y[i] / sc); opt.zero_grad(); loss.backward(); opt.step()
    m.scale = sc; return m


def predict(m, P):
    with torch.no_grad(): return m(normalize(P))[:, 0] * m.scale


def design(m, target, v0, drag, steps=300, lr=0.05):
    """대리 모델의 기울기로 목표 거리에 맞는 각도 찾기 (각도는 10 ~ 80도 안에서)."""
    z = torch.zeros(len(target), requires_grad=True); opt = torch.optim.Adam([z], lr)
    lo, hi = RANGES["angle"]
    for _ in range(steps):
        ang = lo + (hi - lo) * torch.sigmoid(z); pred = m(normalize(dict(v0=v0, angle=ang, drag=drag)))[:, 0] * m.scale
        loss = ((pred - target) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return (lo + (hi - lo) * torch.sigmoid(z)).detach()
