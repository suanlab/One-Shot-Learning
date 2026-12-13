"""한 자리 수 계산 사슬: 「4*7+3*2=」 = ((4×7)+3)×2 를 10으로 나눈 나머지.
생각(중간값) 「8|1|2」 → 답 「>2.」. 앞에서부터 차례로 계산해야 하는 문제입니다."""
import random
import torch

TOK = list("0123456789+*=|>.") + ["_"]          # "_" = 채움(PAD)
STOI = {c: i for i, c in enumerate(TOK)}
VOCAB, PAD, STOP = len(TOK), STOI["_"], STOI["."]
CTX = 64


def problem(rng, k):
    """[시작 수, (연산, 수), ...] · 곱하기는 1 ~ 9, 더하기는 0 ~ 9."""
    ops = []
    for _ in range(k):
        o = rng.choice("+*"); ops.append((o, rng.randint(1, 9) if o == "*" else rng.randint(0, 9)))
    return [rng.randint(0, 9)] + ops


def steps_of(p):
    """연산 길이 (= 생각 단계 수)."""
    return len(p) - 1


def make(count, k_range=(2, 8), seed=0):
    """문제 목록 (연산 2 ~ 8개)."""
    r = random.Random(seed)
    return [problem(r, r.randint(*k_range)) for _ in range(count)]


def partials(p):
    x, out = p[0], []
    for o, v in p[1:]:
        x = (x + v) % 10 if o == "+" else (x * v) % 10; out.append(x)
    return out


def target(p):
    return partials(p)[-1]


def prompt(p):
    return str(p[0]) + "".join(o + str(v) for o, v in p[1:]) + "="


def thought(p):
    return "|".join(map(str, partials(p)))


def cot(p):
    return thought(p) + f">{target(p)}."


def direct(p):
    return f">{target(p)}."


def mixed(p, _r=random.Random(0)):
    """반은 생각하고 반은 바로 답하는 시범 (어느 쪽을 쓸지는 모델이 고름)."""
    return cot(p) if _r.random() < .5 else direct(p)


def thinks(completion):
    """생각을 했는가 (바로 「>」로 시작하지 않음)."""
    return not completion.startswith(">")


def encode(s):
    return [STOI[c] for c in s]


def decode(ids):
    return "".join(TOK[i] for i in ids)


def batch(prompts, completions):
    """오른쪽을 채움으로 맞춘 (ids, 손실 마스크: 답 부분만 1)."""
    seqs = [encode(p + c) for p, c in zip(prompts, completions)]
    T = max(map(len, seqs)); ids = torch.full((len(seqs), T), PAD); mask = torch.zeros(len(seqs), T)
    for i, (s, p) in enumerate(zip(seqs, prompts)):
        ids[i, :len(s)] = torch.tensor(s); mask[i, len(p):len(s)] = 1
    return ids, mask


def answer(completion):
    """「...>2.」에서 답을 꺼냄. 형식이 틀리면 None."""
    if ">" not in completion or not completion.endswith("."):
        return None
    a = completion.rsplit(">", 1)[1][:-1]
    return int(a) if a.isdigit() else None


def steps(completion):
    """생각 부분의 중간값 목록 (형식이 틀린 칸은 None)."""
    head = completion.split(">", 1)[0]
    return [int(x) if x.isdigit() else None for x in head.split("|")] if head else []
