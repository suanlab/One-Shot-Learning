"""실습용 가상 과제 (실제 데이터 아님): 글자 바꾸기 과제들을 섞어 「프롬프트로 과제를 알아듣는」 작은 GPT를 학습.

한 줄 = 프롬프트 + 답. 형식:
    [지시: 거꾸로] abc>cba; kmz>zmk; 문제 qrs>   →  답 "srq;"
- 지시가 있을 수도 없을 수도, 예시가 0 ~ 4개일 수도 있음 → 지시만(제로샷) · 예시만(퓨샷) · 둘 다 모두 학습
- 과제: 거꾸로 · 정렬 · 첫 글자 · 두 번 · 암호(줄마다 새로 정한 글자 바꾸기, 예시로만 알 수 있음)
- 덧셈(네 자리): 바로 답하기 또는 「단계별」이면 자리마다 계산을 쓰고 답
"""
import numpy as np

LETTERS = "abcdefgh"
TASKS = ["거꾸로", "정렬", "첫글자", "두번", "암호"]


def word(rng, lo=3, hi=4):
    return "".join(rng.choice(list(LETTERS), rng.integers(lo, hi + 1)))


def apply(task, w, key=None):
    if task == "거꾸로": return w[::-1]
    if task == "정렬": return "".join(sorted(w))
    if task == "첫글자": return w[0]
    if task == "두번": return w + w
    if task == "암호": return "".join(key.get(c, c) for c in w)
    raise ValueError(task)


def make_key(rng):
    a = list(LETTERS); b = a.copy(); rng.shuffle(b)
    return dict(zip(a, b))


def task_prompt(task, examples, query, instruction=True):
    head = f"[지시: {task}] " if instruction else ""
    shots = "".join(f"{x}>{y}; " for x, y in examples)
    return f"{head}{shots}문제 {query}>"


def task_item(rng, task=None, k=None, instruction=None, wrong=0.0):
    """→ (프롬프트, 답, 정보). wrong: 예시 답을 틀리게 줄 확률 (예시의 함정 실험용)."""
    task = task or TASKS[rng.integers(len(TASKS))]
    key = make_key(rng) if task == "암호" else None
    if instruction is None: instruction = task != "암호" and rng.random() < .5
    if k is None: k = int(rng.integers(0 if instruction else 1, 4))
    ex = []
    for _ in range(k):
        x = word(rng)
        y = apply(task, x, key)
        if rng.random() < wrong: y = apply("거꾸로" if task != "거꾸로" else "정렬", x, key)
        ex.append((x, y))
    q = word(rng)
    if task == "암호" and k:                         # 암호는 예시에 나온 글자로만 문제를 냄 (예시로 풀 수 있게)
        seen = sorted({c for x, _ in ex for c in x})
        q = "".join(rng.choice(seen, len(q)))
    return task_prompt(task, ex, q, instruction), apply(task, q, key) + ";", dict(task=task, k=k, instruction=instruction)


def add_item(rng, steps=None, digits=4):
    """네 자리 덧셈. steps면 「단계별」: 일의 자리부터 자리마다 「합 → 쓰기 올림」을 적고 답."""
    a, b = (int(rng.integers(10 ** (digits - 1), 10 ** digits)) for _ in range(2))
    if steps is None: steps = rng.random() < .5
    p = f"[지시: 덧셈{' 단계별' if steps else ''}] 문제 {a}+{b}="
    if not steps: return p, f"{a + b};", dict(task="덧셈", steps=False)
    sa, sb, c, parts = str(a)[::-1], str(b)[::-1], 0, []
    for i in range(digits):
        s = int(sa[i]) + int(sb[i]) + c
        parts.append(f"{sa[i]}+{sb[i]}+{c}={s}")
        c = s // 10
    return p, " ".join(parts) + f" 답 {a + b};", dict(task="덧셈", steps=True)


def mixture(n, seed=0, p_add=.3):
    rng = np.random.default_rng(seed)
    return [add_item(rng) if rng.random() < p_add else task_item(rng) for _ in range(n)]


VOCAB = sorted(set(LETTERS + "0123456789+=>;: []문제지시답단계별덧셈" + "".join(TASKS)))
