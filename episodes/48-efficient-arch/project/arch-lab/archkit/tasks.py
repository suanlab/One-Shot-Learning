"""합성 과제: 기억 회상(MQAR) · 여러 연산 섞기(전문가 혼합용). 외부 데이터 없음."""
import numpy as np
import torch

VOCAB = 128                                  # 0: 채움 · 1 ~ 63: 열쇠 · 64 ~ 127: 값


def mqar(n, pairs=8, queries=None, seed=0, length=None):
    """열쇠-값 쌍을 늘어놓은 뒤, 열쇠를 다시 물으면 그 값을 맞히기.
    입력: k1 v1 k2 v2 ... | q1 0 q2 0 ...  → 각 q 다음 자리의 정답 = 그 열쇠의 값 (나머지 자리는 -100)."""
    g = np.random.default_rng(seed); queries = queries or pairs
    L = length or 2 * pairs + 2 * queries
    X = np.zeros((n, L), dtype=np.int64); Y = np.full((n, L), -100, dtype=np.int64)
    for i in range(n):
        k = g.choice(np.arange(1, 64), pairs, replace=False); v = g.integers(64, 128, pairs)
        X[i, 0:2 * pairs:2], X[i, 1:2 * pairs:2] = k, v
        q = g.choice(pairs, queries, replace=queries > pairs)
        s = L - 2 * queries
        X[i, s::2] = k[q]; Y[i, s::2] = v[q]
    return torch.as_tensor(X), torch.as_tensor(Y)


@torch.no_grad()
def mqar_acc(model, X, Y, bs=500):
    ok = n = 0
    for i in range(0, len(X), bs):
        p = model(X[i:i + bs]).argmax(-1); m = Y[i:i + bs] != -100
        ok += int((p[m] == Y[i:i + bs][m]).sum()); n += int(m.sum())
    return ok / n


OPS = ["더하기", "빼기", "곱하기", "최대", "최소", "거듭제곱"]


def mix_ops(n, seed=0, P=23):
    """「연산 a b」 → (a op b) mod 23. 연산이 6가지 → 전문가가 나뉘어 맡을 수 있는 문제."""
    g = np.random.default_rng(seed); op = g.integers(0, len(OPS), n); a, b = g.integers(0, P, (2, n))
    f = [lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, np.maximum, np.minimum, lambda a, b: np.array([pow(int(x), int(y) % 5 + 1, P) for x, y in zip(a, b)])]
    y = np.zeros(n, dtype=np.int64)
    for o in range(len(OPS)):
        m = op == o; y[m] = f[o](a[m], b[m]) % P
    X = np.stack([100 + op, 1 + a, 1 + b], 1)                       # 연산 토큰 100 ~ 105 · 수 1 ~ 23
    Y = np.full((n, 3), -100); Y[:, 2] = 64 + y                      # 마지막 자리에서 답 (값 토큰 64 ~)
    return torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(op)
