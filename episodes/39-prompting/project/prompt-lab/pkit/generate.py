"""디코딩: 다음 토큰 확률에서 하나를 고르기를 반복 (그리디 · 온도 · top-k · top-p), KV 캐시로 빠르게."""
import time

import torch


def pick(logits, temperature=1.0, top_k=0, top_p=1.0, gen=None):
    """logits (V,) → 토큰 번호 하나. temperature 0이면 그리디."""
    if temperature == 0:
        return int(logits.argmax())
    p = (logits / temperature).softmax(-1)
    if top_k:
        kth = p.topk(top_k).values[-1]
        p = torch.where(p >= kth, p, torch.zeros_like(p))
    if top_p < 1.0:
        sp, idx = p.sort(descending=True)
        keep = sp.cumsum(0) - sp < top_p                         # 누적 확률이 top_p에 닿을 때까지
        p = torch.zeros_like(p).scatter(0, idx[keep], sp[keep])
    return int(torch.multinomial(p / p.sum(), 1, generator=gen))


@torch.no_grad()
def generate(model, ids, max_new=40, temperature=0.0, top_k=0, top_p=1.0, stop=2, seed=0, cache=True, allowed=None):
    """ids: 시작 토큰 목록 → 이어 쓴 토큰 목록 (stop 토큰에서 멈춤).
    allowed: 고를 수 있는 토큰 번호 목록 (제약 디코딩: 나머지는 확률 0)."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    ids = list(ids)[-model.ctx:]
    caches = [dict() for _ in model.blocks] if cache else None
    out, x, pos = [], torch.tensor([ids]), 0
    for _ in range(max_new):
        if pos + x.shape[1] > model.ctx: break
        logits = model(x, caches, start=pos) if cache else model(torch.tensor([ids + out]))
        z = logits[0, -1]
        if allowed is not None:
            z = torch.full_like(z, float("-inf")).index_copy(0, torch.tensor(allowed), z[allowed])
        nxt = pick(z, temperature, top_k, top_p, gen)
        if nxt == stop: break
        out.append(nxt)
        if cache: pos += x.shape[1]; x = torch.tensor([[nxt]])
    return out


def timed(model, ids, n=40, cache=True):
    t0 = time.perf_counter()
    out = generate(model, ids, n, stop=-1, cache=cache)
    return out, time.perf_counter() - t0
