"""실습용 가상 과제 (실제 데이터 아님): 글자 바꾸기 과제로 「이미 아는 일」과 「새로 가르칠 일」을 만듦.

한 줄 = 프롬프트 + 답.   [지시: 거꾸로] 문제 bdge>   →  답 "egdb;"
- 사전 학습(기본 모델)에서 배우는 과제 여덟 가지: 거꾸로 · 정렬 · 역정렬 · 첫글자 · 끝글자 · 앞둘 · 빼기 · 두번
- 파인튜닝으로 새로 가르칠 과제: 다음(글자마다 알파벳 다음 글자, h 다음은 a) · 회전(첫 글자를 맨 뒤로)
"""
import numpy as np

LETTERS = "abcdefgh"
BASE_TASKS = ["거꾸로", "정렬", "역정렬", "첫글자", "끝글자", "앞둘", "빼기", "두번"]
NEW_TASKS = ["다음", "회전"]


def word(rng, lo=3, hi=5):
    return "".join(rng.choice(list(LETTERS), rng.integers(lo, hi + 1)))


def apply(task, w):
    if task == "거꾸로": return w[::-1]
    if task == "정렬": return "".join(sorted(w))
    if task == "역정렬": return "".join(sorted(w))[::-1]
    if task == "첫글자": return w[0]
    if task == "끝글자": return w[-1]
    if task == "앞둘": return w[:2]
    if task == "빼기": return w[1:]
    if task == "두번": return w + w
    if task == "다음": return "".join(LETTERS[(LETTERS.index(c) + 1) % len(LETTERS)] for c in w)
    if task == "회전": return w[1:] + w[0]
    raise ValueError(task)


def prompt(task, w):
    return f"[지시: {task}] 문제 {w}>"


def item(rng, task, noise=0.0):
    """→ (프롬프트, 답, 과제). noise: 답을 다른 과제의 답으로 잘못 적을 확률 (데이터 품질 실험용)."""
    w = word(rng)
    a = apply(task, w)
    if noise and rng.random() < noise:
        a = apply("거꾸로" if task != "거꾸로" else "정렬", w)
    return prompt(task, w), a + ";", task


def dataset(task, n, seed=0, noise=0.0):
    """파인튜닝용 고정 데이터 n개 (epoch마다 같은 문제를 다시 봄)."""
    rng = np.random.default_rng(seed)
    return [item(rng, task, noise) for _ in range(n)]


def mixture(rng, n, tasks=BASE_TASKS):
    return [item(rng, tasks[rng.integers(len(tasks))]) for _ in range(n)]


VOCAB = sorted(set(LETTERS + ">;: []문제지시" + "".join(BASE_TASKS + NEW_TASKS)))
