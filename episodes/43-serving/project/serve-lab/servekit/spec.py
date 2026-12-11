"""투기적 디코딩(그리디): 작은 초안 모델이 k토큰을 빠르게 미리 쓰고, 큰 모델이 한 번의 계산으로 검사해 맞는 데까지 받아들임.
결과는 큰 모델 혼자 그리디로 쓴 것과 똑같음."""
import time

import torch


def _trim(caches, n):
    for c in caches:
        if "k" in c: c["k"], c["v"] = c["k"][:, :, :n], c["v"][:, :, :n]


@torch.no_grad()
def speculative(target, draft, ids, n, k=4):
    """→ (토큰들, {total, target_calls, accepted(검사마다 받아들인 초안 수)})
    두 캐시에는 늘 「마지막으로 확정한 토큰 직전까지」가 들어 있게 유지 (틀린 초안 자리는 잘라 냄)."""
    t0 = time.perf_counter()
    tc, dc = [dict() for _ in target.blocks], [dict() for _ in draft.blocks]
    seq = list(ids)
    t_logits = target(torch.tensor([seq]), tc, start=0)
    draft(torch.tensor([seq]), dc, start=0)
    out, calls, acc = [int(t_logits[0, -1].argmax())], 1, []
    while len(out) < n:
        base = len(seq) + len(out) - 1
        _trim(tc, base); _trim(dc, base)
        prop, x, dpos = [], torch.tensor([[out[-1]]]), base                # 1) 초안: k토큰을 하나씩 (작아서 빠름)
        for _ in range(k):
            t = int(draft(x, dc, start=dpos)[0, -1].argmax()); dpos += 1
            prop.append(t); x = torch.tensor([[t]])
        tl = target(torch.tensor([[out[-1]] + prop]), tc, start=base)    # 2) 검사: 큰 모델이 k + 1자리를 한 번에
        calls += 1
        pred = tl[0].argmax(-1).tolist()                                 # pred[i] = i번째 자리 다음에 큰 모델이 고를 토큰
        a = 0
        while a < k and prop[a] == pred[a]: a += 1
        acc.append(a)
        out += prop[:a] + [pred[a]]                                      # 맞은 초안 a개 + 큰 모델의 토큰 하나
    return out[:n], dict(total=time.perf_counter() - t0, target_calls=calls, accepted=acc)
