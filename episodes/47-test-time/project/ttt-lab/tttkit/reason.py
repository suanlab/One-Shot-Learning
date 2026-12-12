"""테스트 시간 계산: 작은 GPT로 네 자리 덧셈을 풀고, 여러 번 뽑아 다수결 · 자기 확신 · 검산기로 고르기."""
import time
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

from .model import GPT

VOCAB = list("0123456789+=.")
STOI = {c: i for i, c in enumerate(VOCAB)}
DIG = 4                                                             # 네 자리 + 네 자리
ALEN = DIG + 1                                                      # 답은 다섯 자리 · 앞자리부터 (받아올림을 미리 알아야 해서 어려움)


def encode(s): return [STOI[c] for c in s]
def decode(ids): return "".join(VOCAB[i] for i in ids)


def make_problems(n, digits=DIG, seed=0):
    g = np.random.default_rng(seed); a, b = g.integers(0, 10 ** digits, (2, n))
    return [(f"{x:0{digits}d}+{y:0{digits}d}=", f"{x + y:0{ALEN}d}") for x, y in zip(a, b)]


def train_solver(steps=1500, bs=256, lr=2e-3, seed=0):
    torch.manual_seed(seed); m = GPT(len(VOCAB)); opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=.01)
    t0, hist = time.time(), []
    for i in range(steps):
        P = make_problems(bs, seed=1000 + i); ids = torch.tensor([encode(p + a + ".") for p, a in P])
        logits = m(ids[:, :-1]); L = len(P[0][0])
        loss = F.cross_entropy(logits[:, L - 1:].reshape(-1, len(VOCAB)), ids[:, L:].reshape(-1))
        for gr in opt.param_groups: gr["lr"] = lr * min(1, (i + 1) / 100) * .5 * (1 + np.cos(np.pi * i / steps))
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(float(loss.detach()))
    return m.eval(), dict(loss=hist, seconds=time.time() - t0)


@torch.no_grad()
def sample(m, prompts, n=1, temp=1.0, seed=0):
    """문제마다 n개의 답을 뽑음 → (답 문자열 [문제][n], 로그 확률 합 [문제][n])."""
    g = torch.Generator().manual_seed(seed); ids = torch.tensor([encode(p) for p in prompts]).repeat_interleave(n, 0); lp = torch.zeros(len(ids))
    for _ in range(ALEN):
        logits = m(ids)[:, -1, :10]
        if temp == 0: nxt = logits.argmax(1)
        else: nxt = torch.multinomial((logits / temp).softmax(1), 1, generator=g)[:, 0]
        lp += logits.log_softmax(1).gather(1, nxt[:, None])[:, 0]; ids = torch.cat([ids, nxt[:, None]], 1)
    ans = [decode(r[-ALEN:].tolist()) for r in ids]
    return [ans[i * n:(i + 1) * n] for i in range(len(prompts))], lp.view(len(prompts), n).numpy()


def greedy(m, prompts): return [a[0] for a in sample(m, prompts, 1, temp=0)[0]]


def vote(answers): return Counter(answers).most_common(1)[0][0]


def check(prompt, ans):
    """검산기: 답에서 뒤의 수를 빼면 앞의 수가 나오는지 프로그램으로 확인 (정답을 보지 않음)."""
    a, b = prompt[:-1].split("+"); return int(ans) - int(b) == int(a)
