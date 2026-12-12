"""학습: 글을 <s> … </s> 로 이어 붙여 다음 낱말 맞히기."""
import math
import time

import numpy as np
import torch


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s)


def pack(tok, docs, ctx):
    """문서마다 <s> 문서 </s>, 길이 ctx+1에 맞춰 0으로 채움 (한 줄 = 한 문서)."""
    X = np.zeros((len(docs), ctx + 1), dtype=np.int64)
    for i, d in enumerate(docs):
        ids = tok.encode(d, bos=True, eos=True)[:ctx + 1]; X[i, :len(ids)] = ids
    return X


def train(model, data, steps=3000, bs=64, lr=3e-3, warmup=100, seed=0, log_every=100):
    rng = np.random.default_rng(seed); data = torch.as_tensor(data)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.05)
    hist, t0, run = dict(loss=[], step=[]), time.time(), []
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * s / steps))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        loss = model.loss(data[rng.integers(0, len(data), bs)])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if s % log_every == 0: hist["loss"].append(float(np.mean(run))); hist["step"].append(s); run = []
    model.eval(); hist["seconds"] = time.time() - t0
    return hist
