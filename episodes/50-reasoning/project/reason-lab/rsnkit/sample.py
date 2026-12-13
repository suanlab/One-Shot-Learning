"""생성: 같은 길이의 문제를 묶어 한꺼번에 풀기. 생각 예산을 넘으면 답을 강제로 쓰게 할 수 있음."""
from collections import defaultdict
import torch

from .data import STOI, PAD, STOP, CTX, encode, decode, prompt


@torch.no_grad()
def _gen(m, prompts, max_new, temp, gen, budget=None):
    x = torch.tensor([encode(p) for p in prompts]); n = len(prompts); done = torch.zeros(n, dtype=torch.bool)
    bars = torch.zeros(n, dtype=torch.long); forced = torch.zeros(n, dtype=torch.bool); out = []
    for _ in range(min(max_new, CTX - x.shape[1])):
        logits = m(x)[:, -1]; logits[:, PAD] = -1e9
        if budget is not None: logits[forced, STOI["|"]] = -1e9; logits[forced, STOI[">"]] = -1e9   # 답을 쓰기 시작하면 생각으로 돌아가지 않음
        nxt = logits.argmax(-1) if temp == 0 else torch.multinomial((logits / temp).softmax(-1), 1, generator=gen)[:, 0]
        if budget is not None:                                       # 부분합을 budget개 쓴 뒤에는 「|」 대신 「>」를 강제
            first = len(out) == 0
            over = ~forced & ((budget == 0) & first | (nxt == STOI["|"]) & (bars + 1 >= budget))
            nxt = torch.where(over, torch.full_like(nxt, STOI[">"]), nxt)
            forced |= nxt == STOI[">"]; bars += (nxt == STOI["|"]).long()
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt); out.append(nxt); done |= nxt == STOP
        x = torch.cat([x, nxt[:, None]], 1)
        if done.all(): break
    res = []
    for row in torch.stack(out, 1).tolist():
        s = decode([t for t in row if t != PAD]); res.append(s[: s.index(".") + 1] if "." in s else s)
    return res


def solve(m, problems, k=1, temp=0.0, max_new=40, seed=0, budget=None):
    """문제마다 k개의 풀이 (temp=0이면 탐욕). 반환: 문제 순서대로 풀이 목록의 목록."""
    gen = torch.Generator().manual_seed(seed); groups = defaultdict(list)
    for i, p in enumerate(problems): groups[len(p)].append(i)
    res = [None] * len(problems)
    for _, idx in groups.items():
        prs = [prompt(problems[i]) for i in idx for _ in range(k)]
        outs = _gen(m, prs, max_new, temp, gen, budget)
        for j, i in enumerate(idx): res[i] = outs[j * k:(j + 1) * k]
    return res
