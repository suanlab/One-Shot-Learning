"""학습: 프롬프트 + 답을 한 줄로 이어, 답 부분만 손실 (지시 따르기와 같은 방식)."""
import math
import time

import numpy as np
import torch


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s)


def batchify(tok, items, ctx):
    X = np.zeros((len(items), ctx), dtype=np.int64); M = np.zeros_like(X, dtype=bool)
    for i, (p, a, *_) in enumerate(items):
        pi, ai = tok.encode(p, bos=True), tok.encode(a)
        seq = (pi + ai)[:ctx]
        X[i, :len(seq)] = seq; M[i, len(pi):len(seq)] = True
    return torch.as_tensor(X), torch.as_tensor(M)


def train(model, tok, sampler, steps=2000, bs=48, lr=2e-3, warmup=100, seed=0, log_every=50, eval_fn=None, eval_every=0):
    """sampler(rng, n) → 새 문제 n개 (매 걸음 새로 뽑으므로 외우지 못하고 규칙을 배워야 함)."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1)
    hist, run, t0 = dict(loss=[], step=[], eval=[]), [], time.time()
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        X, M = batchify(tok, sampler(rng, bs), model.ctx)
        loss = model.loss(X, M)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if s % log_every == 0:
            hist["loss"].append(float(np.mean(run))); hist["step"].append(s); run = []
        if eval_fn and eval_every and s % eval_every == 0:
            hist["eval"].append((s, eval_fn()))
    model.eval(); hist["seconds"] = time.time() - t0
    return hist
