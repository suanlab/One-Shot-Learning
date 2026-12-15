"""채점: 과제마다 새 문제(학습에 안 쓴 seed)로 정답률."""
import numpy as np

from tasks import item, BASE_TASKS
from .generate import answer


def test_set(task, n=60, seed=999):
    rng = np.random.default_rng(seed + sum(map(ord, task)) % 1000)
    return [item(rng, task) for _ in range(n)]


def accuracy(model, tok, items):
    return float(np.mean([answer(model, tok, p) == a.rstrip(";") for p, a, *_ in items]))


def report(model, tok, new=("다음",), n=60):
    """→ {과제: 정답률, '옛 과제 평균': …}"""
    r = {t: accuracy(model, tok, test_set(t, n)) for t in list(new) + BASE_TASKS}
    r["옛 과제 평균"] = float(np.mean([r[t] for t in BASE_TASKS]))
    return r
