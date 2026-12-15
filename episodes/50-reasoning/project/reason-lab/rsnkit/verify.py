"""검증: 답 맞히기(outcome reward), 과정 확인(부분합), 다수결."""
from collections import Counter

from .data import answer, steps, partials, target


def correct(p, completion):
    return answer(completion) == target(p)


def step_ok(p, completion):
    """중간값이 하나도 빠짐없이 맞는가 (process reward의 정답)."""
    return steps(completion) == partials(p)


def step_frac(p, completion):
    want = partials(p); got = steps(completion)
    return sum(a == b for a, b in zip(got, want)) / len(want) if want else 1.0


def vote(completions):
    a = [answer(c) for c in completions if answer(c) is not None]
    return Counter(a).most_common(1)[0][0] if a else None


def accuracy(problems, sols):
    """sols: 문제마다 풀이 목록 → 첫 풀이의 정답률."""
    return sum(correct(p, s[0]) for p, s in zip(problems, sols)) / len(problems)


def pass_at(problems, sols, k):
    return sum(any(correct(p, c) for c in s[:k]) for p, s in zip(problems, sols)) / len(problems)
