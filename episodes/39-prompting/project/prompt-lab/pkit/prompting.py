"""프롬프트 실험 도구: 답 받기 · 채점 · 제약 디코딩 · 다수결(자기 일관성) · 템플릿 비교."""
from collections import Counter

import numpy as np

from .generate import generate


def answer(model, tok, prompt, temperature=0.0, seed=0, allowed=None, max_new=48):
    """프롬프트 → 모델이 쓴 답 (「;」 전까지)."""
    ids = generate(model, tok.encode(prompt, bos=True), max_new, temperature=temperature, seed=seed,
                   stop=tok.stoi[";"], allowed=allowed)
    return tok.decode(ids)


def final(text):
    """단계별 답이면 「답 」 뒤만, 아니면 그대로."""
    return text.split("답 ")[-1].strip()


def correct(output, target):
    return final(output) == final(target.rstrip(";"))


def vote(model, tok, prompt, n=5, temperature=0.8, seed=0):
    """자기 일관성: n번 뽑아 최종 답의 다수결 → (답, 표 수, 뽑은 답들)."""
    outs = [final(answer(model, tok, prompt, temperature, seed + i)) for i in range(n)]
    best, cnt = Counter(outs).most_common(1)[0]
    return best, cnt, outs


def allowed_ids(tok, chars):
    return [tok.stoi[c] for c in chars] + [tok.stoi[";"]]


def accuracy(model, tok, items, **kw):
    return float(np.mean([correct(answer(model, tok, p, **kw), a) for p, a, *_ in items]))
