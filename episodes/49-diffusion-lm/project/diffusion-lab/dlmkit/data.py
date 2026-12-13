"""덧셈 문장 「aa+bb=ccc」: 숫자 토큰으로 된 작은 언어. 맞는 문장인지 바로 검사할 수 있습니다."""
import random
import torch

DIG = "0123456789"
TOK = list(DIG) + ["+", "=", "_"]          # "_" = 가림(마스크) 토큰
STOI = {c: i for i, c in enumerate(TOK)}
VOCAB, MASK = len(TOK), STOI["_"]
L = 9                                        # aa+bb=ccc


def fmt(a, b):
    return f"{a:02d}+{b:02d}={a + b:03d}"


def encode(s):
    return torch.tensor([STOI[c] for c in s])


def decode(t):
    return "".join(TOK[int(i)] for i in t)


def make(n, seed=0):
    """덧셈 문장 n개 (LongTensor n × 9)."""
    r = random.Random(seed)
    return torch.stack([encode(fmt(r.randrange(100), r.randrange(100))) for _ in range(n)])


def valid(s):
    """형식이 맞고 계산이 맞는 문장인가."""
    if len(s) != L or s[2] != "+" or s[5] != "=" or not (s[:2] + s[3:5] + s[6:]).isdigit():
        return False
    return int(s[:2]) + int(s[3:5]) == int(s[6:])


def well_formed(s):
    return len(s) == L and s[2] == "+" and s[5] == "=" and (s[:2] + s[3:5] + s[6:]).isdigit()
