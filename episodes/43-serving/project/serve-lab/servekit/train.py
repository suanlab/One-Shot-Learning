"""다음 글자 예측 학습 (글에서 아무 자리나 잘라 온 창)."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F


def train(model, data, steps=800, bs=32, T=128, lr=2e-3, warmup=50, seed=0):
    rng = np.random.default_rng(seed)
    data = torch.as_tensor(data)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1)
    hist, t0 = [], time.time()
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        i = rng.integers(0, len(data) - T - 1, bs)
        x = torch.stack([data[j:j + T] for j in i]); y = torch.stack([data[j + 1:j + T + 1] for j in i])
        loss = F.cross_entropy(model(x).reshape(-1, model.head.out_features), y.reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        hist.append(loss.item())
    model.eval()
    return dict(loss=hist, seconds=time.time() - t0)
