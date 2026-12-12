import time
import numpy as np
import torch
import torch.nn.functional as F


def set_seed(s): torch.manual_seed(s); np.random.seed(s)


def train(model, X, Y, steps=1500, bs=64, lr=3e-3, aux=0.0, seed=0, log=50):
    set_seed(seed); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01); hist, t0 = [], time.time()
    for i in range(steps):
        b = torch.randint(0, len(X), (bs,)); out = model(X[b])
        loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), Y[b].reshape(-1), ignore_index=-100)
        if aux: loss = loss + aux * model.aux()
        for g in opt.param_groups: g["lr"] = lr * min(1, (i + 1) / 100) * .5 * (1 + np.cos(np.pi * i / steps))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if i % log == 0 or i == steps - 1: hist.append((i, float(loss.detach())))
    return dict(loss=hist, seconds=time.time() - t0)


@torch.no_grad()
def timeit(f, reps=3):
    f(); t = time.perf_counter()
    for _ in range(reps): f()
    return (time.perf_counter() - t) / reps
