"""지도 학습(SFT): 문제 → 정답 풀이를 따라 쓰기."""
import math
import random
import time
import torch
import torch.nn.functional as F

from .data import batch


def set_seed(s):
    torch.manual_seed(s); random.seed(s)


def seq_logp(m, ids, mask, offset=0):
    """마스크된 자리(답 부분)의 토큰 로그 확률 (B, T-1)."""
    lp = F.log_softmax(m(ids[:, :-1], offset), -1).gather(-1, ids[:, 1:, None])[..., 0]
    return lp * mask[:, 1:]


def sft(m, problems, fmt, steps=2000, bs=64, lr=1e-3, seed=0, log=100, shift=False):
    """fmt: 문제 → 풀이 문자열 (cot 또는 direct). shift=True면 위치 번호를 무작위로 밀어 학습.
    반환: dict(loss=[(step, loss)], seconds)"""
    from .data import prompt, CTX
    set_seed(seed); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01); hist, t0, run = [], time.time(), None
    rng = random.Random(seed)
    for s in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = lr * min(1, s / 100) * 0.5 * (1 + math.cos(math.pi * s / steps))
        P = rng.sample(problems, bs); ids, mask = batch([prompt(p) for p in P], [fmt(p) for p in P])
        off = rng.randint(0, CTX - ids.shape[1]) if shift else 0
        loss = -seq_logp(m, ids, mask, off).sum() / mask[:, 1:].sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        run = loss.item() if run is None else .95 * run + .05 * loss.item()
        if s % log == 0 or s == 1: hist.append((s, run))
    return dict(loss=hist, seconds=time.time() - t0)


def sft_pairs(m, prompts, completions, steps=300, bs=64, lr=3e-4, seed=0):
    """(문제, 풀이) 쌍을 그대로 따라 쓰기 — 거절 샘플링 파인튜닝에서 씀."""
    set_seed(seed); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01); rng = random.Random(seed); t0 = time.time()
    idx = list(range(len(prompts)))
    for s in range(1, steps + 1):
        b = [rng.choice(idx) for _ in range(bs)]; ids, mask = batch([prompts[i] for i in b], [completions[i] for i in b])
        loss = -seq_logp(m, ids, mask).sum() / mask[:, 1:].sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return dict(seconds=time.time() - t0)
