"""프롬프트 캐싱: 여러 요청이 같은 앞부분(시스템 프롬프트 · 문서)을 쓰면, 그 부분의 KV 캐시를 한 번만 계산해 나눠 씀."""
import time

import torch


@torch.no_grad()
def prefix_cache(model, prefix_ids):
    caches = [dict() for _ in model.blocks]
    model(torch.tensor([prefix_ids]), caches, start=0)
    return caches


def clone(caches):
    return [{k: v.clone() for k, v in c.items()} for c in caches]


@torch.no_grad()
def first_token(model, ids, caches=None, start=0):
    """프롬프트 뒷부분만 계산해 첫 토큰까지 걸린 시간 → (토큰, 초)"""
    t0 = time.perf_counter()
    caches = caches if caches is not None else [dict() for _ in model.blocks]
    logits = model(torch.tensor([ids]), caches, start=start)
    return int(logits[0, -1].argmax()), time.perf_counter() - t0
