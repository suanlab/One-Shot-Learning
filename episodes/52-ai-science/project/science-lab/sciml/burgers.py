"""1차원 버거스 방정식 u_t + u u_x = ν u_xx (주기 경계) 풀이기와 데이터."""
import math
import numpy as np


def random_init(n, nx, seed=0, modes=4):
    """부드러운 무작위 초기 조건 (낮은 주파수 사인 · 코사인 합)."""
    r = np.random.default_rng(seed); x = np.linspace(0, 2 * math.pi, nx, endpoint=False); u = np.zeros((n, nx))
    for k in range(1, modes + 1):
        u += (r.normal(size=(n, 1)) * np.sin(k * x) + r.normal(size=(n, 1)) * np.cos(k * x)) / k
    return u


def solve(u0, T=1.0, nu=0.05, dt=None):
    """유사 스펙트럼 + 4차 룽게-쿠타. u0 (n, nx) → u(T) (n, nx)."""
    n, nx = u0.shape; k = np.fft.rfftfreq(nx, d=1 / nx) * 1.0
    dt = dt or min(5e-3, 1.0 / (nu * (nx / 3) ** 2), 0.5 * (2 * math.pi / nx) / (np.abs(u0).max() + 1e-6))
    steps = int(math.ceil(T / dt)); dt = T / steps

    keep = (k < nx / 3).astype(float)                                  # 2/3 규칙으로 엘리어싱 제거

    def rhs(u):
        uh = np.fft.rfft(u, axis=1) * keep; u = np.fft.irfft(uh, n=nx, axis=1)
        nl = np.fft.rfft(0.5 * u ** 2, axis=1) * keep                     # 보존형: u u_x = (u²/2)_x
        return np.fft.irfft(-1j * k * nl - nu * k ** 2 * uh, n=nx, axis=1)

    u = u0.copy()
    for _ in range(steps):
        a = rhs(u); b = rhs(u + dt / 2 * a); c = rhs(u + dt / 2 * b); d = rhs(u + dt * c); u = u + dt / 6 * (a + 2 * b + 2 * c + d)
    return u


def make(n, nx=64, seed=0, T=1.0, nu=0.05, solve_nx=None):
    """초기 조건 → T초 뒤. solve_nx가 있으면 더 촘촘한 격자에서 풀고 nx로 솎아냄."""
    fine = solve_nx or nx; u0f = random_init(n, fine, seed); uTf = solve(u0f, T, nu); s = fine // nx
    return u0f[:, ::s].astype(np.float32), uTf[:, ::s].astype(np.float32)
