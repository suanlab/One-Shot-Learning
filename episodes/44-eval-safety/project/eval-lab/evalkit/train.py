"""학습 (글 조각마다 손실 여부) · 답 받기(확신도 포함)."""
import math
import time

import numpy as np
import torch

from world import ALL_NAMES


class Chars:
    def __init__(self, texts, names=ALL_NAMES):
        self.names = set(names)
        self.itos = ["<pad>", "<s>"] + sorted(set("".join(texts))) + sorted(self.names)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, text, bos=False):
        ids, i = [1] if bos else [], 0
        while i < len(text):
            if text[i:i + 2] in self.names: ids.append(self.stoi[text[i:i + 2]]); i += 2
            else: ids.append(self.stoi.get(text[i], 0)); i += 1
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i > 1)

    def __len__(self):
        return len(self.itos)


def batchify(tok, items):
    seqs = []
    for parts in items:
        ids, mask = [1], [False]
        for t, m in parts:
            e = tok.encode(t); ids += e; mask += [m] * len(e)
        seqs.append((ids, mask))
    T = max(len(i) for i, _ in seqs)
    X = torch.zeros(len(items), T, dtype=torch.long); M = torch.zeros_like(X, dtype=torch.bool)
    for k, (i, m) in enumerate(seqs):
        X[k, :len(i)] = torch.tensor(i); M[k, :len(m)] = torch.tensor(m)
    return X, M


def train(model, tok, draw, steps=2000, bs=64, lr=2e-3, warmup=100, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1)
    hist, t0 = [], time.time()
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        X, M = batchify(tok, [draw(rng) for _ in range(bs)])
        loss = model.loss(X, M)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        hist.append(loss.item())
    model.eval()
    return dict(loss=hist, seconds=time.time() - t0)


@torch.no_grad()
def answer(model, tok, prompt, max_new=40, stop=";"):
    """→ (답, 확신도 = 고른 토큰들의 확률의 기하 평균)"""
    ids = tok.encode(prompt, bos=True)
    caches = [dict() for _ in model.blocks]
    out, x, pos, logp, k = [], torch.tensor([ids]), 0, 0.0, 0
    for _ in range(max_new):
        p = model(x, caches, start=pos)[0, -1].softmax(-1)
        nxt = int(p.argmax()); logp += math.log(float(p[nxt]) + 1e-12); k += 1
        if tok.itos[nxt] == stop: break
        out.append(nxt); pos += x.shape[1]; x = torch.tensor([[nxt]])
    return tok.decode(out).strip(), math.exp(logp / max(k, 1))
