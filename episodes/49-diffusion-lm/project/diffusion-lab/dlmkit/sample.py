"""생성: AR은 왼쪽부터 한 토큰씩, 확산은 다 가린 상태에서 여러 토큰을 한꺼번에 채움."""
import torch

from .data import MASK, L


@torch.no_grad()
def ar_generate(m, n, bos, prefix=None, temp=1.0, seed=0):
    """prefix: (n, P) 이미 주어진 앞부분. 반환 (n, L)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.full((n, 1), bos) if prefix is None else torch.cat([torch.full((n, 1), bos), prefix], 1)
    while x.shape[1] < L + 1:
        p = (m(x)[:, -1] / temp).softmax(-1); p[:, MASK:] = 0          # 가림 · 시작 토큰은 뽑지 않음
        x = torch.cat([x, torch.multinomial(p, 1, generator=g)], 1)
    return x[:, 1:]


@torch.no_grad()
def diffuse(m, n, steps, order="random", init=None, temp=1.0, seed=0, trace=False):
    """가림 토큰 → 원래 토큰. steps번에 나눠 가린 자리를 채움.
    order: "random"(무작위 자리), "confident"(확신이 큰 자리부터, LLaDA식), "left"(왼쪽부터, 반자기회귀).
    init: (n, L) 일부가 주어진 시작 상태 (채우기용). 이미 채운 토큰은 다시 바꾸지 않음."""
    g = torch.Generator().manual_seed(seed)
    x = torch.full((n, L), MASK) if init is None else init.clone(); hist = [x.clone()]
    for s in range(steps):
        msk = x == MASK; left = msk.sum(1)
        if left.max() == 0: break
        k = torch.ceil(left.float() / (steps - s)).long()        # 이번에 채울 개수
        logits = m(x) / temp; logits[..., MASK] = -1e9
        p = logits.softmax(-1); tok = torch.multinomial(p.flatten(0, 1), 1, generator=g).view(n, L)
        if order == "confident": score = p.gather(-1, tok[..., None])[..., 0]
        elif order == "left": score = 1 - torch.arange(L).float()[None].expand(n, L) / L
        else: score = torch.rand(n, L, generator=g)
        score = torch.where(msk, score, torch.full_like(score, -1.0))
        r = score.argsort(1, descending=True).argsort(1)            # 자리별 순위
        pick = msk & (r < k[:, None])
        x = torch.where(pick, tok, x)
        if trace: hist.append(x.clone())
    return (x, hist) if trace else x


@torch.no_grad()
def diffuse_blocks(m, n, block, steps_per_block, order="confident", seed=0):
    """블록 확산(반자기회귀): 왼쪽 블록부터 차례로, 블록 안에서만 확산으로 채움."""
    g = torch.Generator().manual_seed(seed); x = torch.full((n, L), MASK); pos = torch.arange(L)
    for b0 in range(0, L, block):
        inb = (pos >= b0) & (pos < b0 + block)
        for s in range(steps_per_block):
            msk = (x == MASK) & inb; left = msk.sum(1)
            if left.max() == 0: break
            k = torch.ceil(left.float() / (steps_per_block - s)).long()
            logits = m(x); logits[..., MASK] = -1e9; p = logits.softmax(-1)
            tok = torch.multinomial(p.flatten(0, 1), 1, generator=g).view(n, L)
            score = p.gather(-1, tok[..., None])[..., 0] if order == "confident" else torch.rand(n, L, generator=g)
            score = torch.where(msk, score, torch.full_like(score, -1.0)); r = score.argsort(1, descending=True).argsort(1)
            x = torch.where(msk & (r < k[:, None]), tok, x)
    return x
