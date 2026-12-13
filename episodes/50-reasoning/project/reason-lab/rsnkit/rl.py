"""GRPO: 문제마다 G개를 뽑아 그룹 안에서 보상을 표준화한 것을 이점(advantage)으로 씀. 가치 함수 없음."""
import copy
import random
import time
import torch

from .data import prompt, batch
from .sample import solve
from .train import seq_logp


def grpo(m, problems, reward, steps=100, P=16, G=8, lr=2e-5, beta=0.02, temp=1.0, seed=0, log=5, test=None):
    """reward(문제, 풀이) → 실수. 반환: dict(step, reward, acc, kl, zero, len, think, seconds)"""
    ref = copy.deepcopy(m).eval(); [p.requires_grad_(False) for p in ref.parameters()]
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0); rng = random.Random(seed)
    hist = dict(step=[], reward=[], acc=[], kl=[], zero=[], len=[], think=[]); t0 = time.time()
    by_len = {}
    for p in problems: by_len.setdefault(len(p), []).append(p)
    lens = sorted(n for n in by_len if len(by_len[n]) >= P)
    for s in range(1, steps + 1):
        n = rng.choice(lens); pool = by_len[n]; probs = rng.sample(pool, P)
        m.eval(); sols = solve(m, probs, k=G, temp=temp, seed=seed * 100000 + s); m.train()
        R = torch.tensor([[reward(p, c) for c in sol] for p, sol in zip(probs, sols)], dtype=torch.float)
        A = (R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)          # 그룹 안 표준화
        ids, mask = batch([prompt(p) for p in probs for _ in range(G)], [c for sol in sols for c in sol])
        lp = seq_logp(m, ids, mask)
        with torch.no_grad(): lr_ = seq_logp(ref, ids, mask)
        d = (lr_ - lp) * mask[:, 1:]; kl = (d.exp() - d - 1) * mask[:, 1:]               # k3 KL 추정
        L = mask[:, 1:].sum(1).clamp(min=1)
        loss = (-(A.flatten()[:, None] * lp).sum(1) / L + beta * kl.sum(1) / L).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if s % log == 0 or s == 1:
            hist["step"].append(s); hist["reward"].append(R.mean().item()); hist["kl"].append((kl.sum() / mask[:, 1:].sum()).item())
            hist["zero"].append(((R.std(1) == 0).float().mean()).item())
            flat = [c for sol in sols for c in sol]
            hist["len"].append(sum(map(len, flat)) / len(flat)); hist["think"].append(sum(not c.startswith(">") for c in flat) / len(flat))
            if test is not None:
                from .verify import accuracy
                m.eval(); hist["acc"].append(accuracy(test, solve(m, test))); m.train()
    m.eval(); hist["seconds"] = time.time() - t0
    return hist


def rft(m, problems, reward, n_prompts=1000, k=8, steps=300, lr=3e-4, seed=0):
    """거절 샘플링 파인튜닝: 문제마다 k개를 뽑아 보상이 1인 풀이만 모아 다시 지도 학습."""
    from .train import sft_pairs
    rng = random.Random(seed); probs = rng.sample(problems, n_prompts); t0 = time.time()
    sols = solve(m, probs, k=k, temp=1.0, seed=seed)
    keep = {(prompt(p), c) for p, sol in zip(probs, sols) for c in sol if reward(p, c) >= 1}
    pr, co = zip(*sorted(keep)); sft_pairs(m, list(pr), list(co), steps=steps, lr=lr, seed=seed); m.eval()
    return dict(kept=len(keep), solved=sum(any(reward(p, c) >= 1 for c in sol) for p, sol in zip(probs, sols)) / n_prompts, seconds=time.time() - t0)
