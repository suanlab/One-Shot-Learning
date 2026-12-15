"""생성: 캐시 없이 · KV 캐시로 · 여러 요청을 한 번에(배치). 시간을 재며 (첫 토큰까지 TTFT · 토큰당 시간 TPOT)."""
import time

import torch


@torch.no_grad()
def generate(model, ids, n, cache=True):
    """그리디로 n토큰 → (토큰들, {ttft, tpot, total})"""
    model.eval()
    ids = list(ids)
    t0 = time.perf_counter()
    if cache:
        caches = [dict() for _ in model.blocks]
        logits = model(torch.tensor([ids]), caches, start=0)              # prefill: 프롬프트 전체를 한 번에
        pos = len(ids)
    else:
        logits = model(torch.tensor([ids]))
    nxt = int(logits[0, -1].argmax()); out = [nxt]
    ttft = time.perf_counter() - t0
    for _ in range(n - 1):                                               # 디코드: 한 토큰씩
        if cache:
            logits = model(torch.tensor([[nxt]]), caches, start=pos); pos += 1
        else:
            logits = model(torch.tensor([ids + out]))                     # 캐시 없음: 매번 처음부터 다시
        nxt = int(logits[0, -1].argmax()); out.append(nxt)
    total = time.perf_counter() - t0
    return out, dict(ttft=ttft, tpot=(total - ttft) / max(1, n - 1), total=total)


@torch.no_grad()
def generate_batch(model, batch, n):
    """batch: 길이가 같은 프롬프트 B개 → (B × n 토큰, 걸린 시간) · 한 번의 계산으로 B개 요청을 함께."""
    model.eval()
    x = torch.tensor(batch)
    t0 = time.perf_counter()
    caches = [dict() for _ in model.blocks]
    logits = model(x, caches, start=0); pos = x.shape[1]
    nxt = logits[:, -1].argmax(-1, keepdim=True); outs = [nxt]
    for _ in range(n - 1):
        logits = model(nxt, caches, start=pos); pos += 1
        nxt = logits[:, -1].argmax(-1, keepdim=True); outs.append(nxt)
    return torch.cat(outs, 1).tolist(), time.perf_counter() - t0


def cache_bytes(layers, heads, d_head, length, batch=1, bytes_per=2):
    """KV 캐시 크기 = 2(K · V) × 층 × 헤드 × 헤드 차원 × 길이 × 배치 × 숫자 하나의 바이트."""
    return 2 * layers * heads * d_head * length * batch * bytes_per
