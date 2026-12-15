"""작은 VLA: 위에서 본 그림(로봇 · 빨간 목표 · 파란 목표) + 지시문 → 행동."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import Env, T_MAX, GOAL_TOL, clip

WORDS = ["빨간", "파란", "목표로", "가"]
G = 24


def scene(n, seed=0):
    """로봇은 왼쪽, 두 목표는 오른쪽 위아래 어딘가. 지시문 번호(0 = 빨강, 1 = 파랑)."""
    g = torch.Generator().manual_seed(seed); env = Env(); env.reset(n, seed)
    a = torch.stack([0.6 + 0.3 * torch.rand(n, generator=g), 0.25 + 0.5 * torch.rand(n, generator=g)], 1)
    b = torch.stack([0.6 + 0.3 * torch.rand(n, generator=g), -0.25 - 0.5 * torch.rand(n, generator=g)], 1)
    flip = torch.rand(n, generator=g) < .5; red = torch.where(flip[:, None], b, a); blue = torch.where(flip[:, None], a, b)
    instr = torch.randint(0, 2, (n,), generator=g)
    return env, red, blue, instr


def render(pos, red, blue):
    """좌표 → 3채널 24×24 그림 (Gauss 점)."""
    xs = torch.linspace(-1.1, 1.1, G); X, Y = torch.meshgrid(xs, xs, indexing="xy")
    def blob(p): return torch.exp(-((X - p[:, 0, None, None]) ** 2 + (Y - p[:, 1, None, None]) ** 2) / 0.01)
    return torch.stack([blob(pos), blob(red), blob(blue)], 1)


def tokens(instr):
    """지시문 → 단어 번호 (「빨간 목표로 가」 · 「파란 목표로 가」)."""
    return torch.stack([instr, torch.full_like(instr, 2), torch.full_like(instr, 3)], 1)


def text(instr):
    return " ".join(WORDS[i] for i in tokens(instr[None])[0].tolist())


class VLA(nn.Module):
    """그림 인코더(CNN) + 지시문 임베딩 → 행동. use_text=False면 지시문을 보지 않음."""
    def __init__(self, use_text=True, d=64):
        super().__init__(); self.use_text = use_text
        self.cnn = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 6 * 6, d))
        self.emb = nn.Embedding(len(WORDS), d); self.head = nn.Sequential(nn.Linear(2 * d, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, img, tok):
        z = self.cnn(img); t = self.emb(tok).mean(1) if self.use_text else torch.zeros_like(z)
        return self.head(torch.cat([z, t], 1)) / 10


def demos(n_eps, seed=0):
    env, red, blue, instr = scene(n_eps, seed); goal = torch.where((instr == 0)[:, None], red, blue)
    I, Tk, A = [], [], []
    for t in range(T_MAX):
        a = clip(goal - env.pos); I.append(render(env.pos, red, blue)); Tk.append(tokens(instr)); A.append(a)
        env.pos = env.pos + a
        if ((env.pos - goal).norm(dim=1) < GOAL_TOL).all(): break
    return torch.cat(I), torch.cat(Tk), torch.cat(A)


def fit(m, I, Tk, A, steps=1500, bs=128, lr=1e-3, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr); g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(len(I), (bs,), generator=g); loss = F.mse_loss(m(I[i], Tk[i]), A[i]) / 0.01
        opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def evaluate(m, n=200, seed=99, swap=False):
    """지시한 목표에 닿으면 성공 · 다른 목표에 먼저 닿으면 실패. swap=True면 지시를 반대로 바꿔 줌."""
    env, red, blue, instr = scene(n, seed); instr = 1 - instr if swap else instr
    goal = torch.where((instr == 0)[:, None], red, blue); other = torch.where((instr == 0)[:, None], blue, red)
    ok = torch.zeros(n, dtype=torch.bool); wrong = torch.zeros(n, dtype=torch.bool); path = [env.pos.clone()]
    for t in range(T_MAX):
        a = clip(m(render(env.pos, red, blue), tokens(instr))); live = ~(ok | wrong)
        env.pos = torch.where(live[:, None], env.pos + a, env.pos); path.append(env.pos.clone())
        ok |= live & ((env.pos - goal).norm(dim=1) < GOAL_TOL); wrong |= live & ~ok & ((env.pos - other).norm(dim=1) < GOAL_TOL)
    return dict(success=ok.float().mean().item(), wrong=wrong.float().mean().item(), path=torch.stack(path, 1), red=red, blue=blue, instr=instr)
