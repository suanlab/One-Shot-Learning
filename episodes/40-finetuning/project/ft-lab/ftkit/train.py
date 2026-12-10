"""학습: 프롬프트 + 답을 한 줄로 이어 답 부분만 손실. 사전 학습(매 걸음 새 문제)과 미세 조정(고정 데이터) 모두."""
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


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def count(model):
    """(학습하는 파라미터 수, 전체 파라미터 수)"""
    return sum(p.numel() for p in trainable(model)), sum(p.numel() for p in model.parameters())


def train(model, tok, data, steps=300, bs=32, lr=1e-3, warmup=20, seed=0, wd=0.0, eval_fn=None, eval_every=0, val=None):
    """data: 문제 목록(고정 데이터, 미세 조정) 또는 함수 sampler(rng, n)(매 걸음 새 문제, 사전 학습).
    requires_grad가 켜진 파라미터만 학습 (전체 · 일부 · LoRA 모두 같은 함수)."""
    rng = np.random.default_rng(seed)
    params = trainable(model)
    opt = torch.optim.AdamW(params, lr=lr, betas=(.9, .95), weight_decay=wd)
    hist, t0 = dict(step=[], loss=[], val=[], eval=[]), time.time()
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        batch = data(rng, bs) if callable(data) else [data[i] for i in rng.integers(0, len(data), bs)]
        X, M = batchify(tok, batch, model.ctx)
        loss = model.loss(X, M)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hist["step"].append(s); hist["loss"].append(loss.item())
        if val is not None and (s % 10 == 0 or s == 1):
            model.eval()
            with torch.no_grad(): hist["val"].append((s, model.loss(*batchify(tok, val, model.ctx)).item()))
        if eval_fn and eval_every and s % eval_every == 0:
            hist["eval"].append((s, eval_fn()))
    model.eval(); hist["seconds"] = time.time() - t0
    return hist
