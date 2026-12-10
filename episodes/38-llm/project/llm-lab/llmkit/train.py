"""학습: 사전 학습(문서 이어 쓰기)과 지시 따르기(질문 · 답, 답 부분만 손실)."""
import math
import time

import numpy as np
import torch


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad) - m.tok.weight.numel() * 0


def pack(tok, docs, ctx):
    """문서를 <s> 문서 </s> 로 이어 붙인 긴 토큰 줄 → ctx+1 길이 조각들."""
    ids = []
    for d in docs: ids += tok.encode(d, bos=True, eos=True)
    n = (len(ids) - 1) // ctx
    a = np.array(ids[:n * ctx + 1])
    return np.stack([a[i * ctx:(i + 1) * ctx + 1] for i in range(n)])


def sft_batch(tok, pairs, ctx):
    """(프롬프트, 답) → 토큰 (N, ctx) + 답 위치 마스크."""
    X = np.zeros((len(pairs), ctx), dtype=np.int64); M = np.zeros_like(X, dtype=bool)
    for i, (p, a) in enumerate(pairs):
        pi, ai = tok.encode(p, bos=True), tok.encode(a, eos=True)
        seq = (pi + ai)[:ctx]
        X[i, :len(seq)] = seq; M[i, len(pi):len(seq)] = True
    return X, M


def train(model, data, steps=1500, bs=32, lr=3e-3, mask=None, warmup=100, seed=0, eval_fn=None, eval_every=0, log_every=50):
    """data (N, L) 토큰 배열. 코사인 학습률 · AdamW. → dict(loss, step, eval, seconds)"""
    rng = np.random.default_rng(seed)
    data = torch.as_tensor(data); mask = None if mask is None else torch.as_tensor(mask)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1)
    hist, t0, run = dict(loss=[], step=[], eval=[]), time.time(), []
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        b = rng.integers(0, len(data), bs)
        loss = model.loss(data[b], None if mask is None else mask[b])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if s % log_every == 0:
            hist["loss"].append(float(np.mean(run))); hist["step"].append(s); run = []
        if eval_fn and eval_every and s % eval_every == 0:
            hist["eval"].append((s, eval_fn()))
    model.eval()
    hist["seconds"] = time.time() - t0
    return hist
