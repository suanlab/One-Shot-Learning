"""키워드 검색 BM25: 글자 두 개씩(바이그램)을 낱말로 보고, 드문 낱말이 겹칠수록 높은 점수."""
import math
from collections import Counter

import numpy as np


def tokens(text):
    """한국어는 띄어쓰기 · 조사 때문에 낱말 단위가 불안정 → 글자 바이그램 (공백 · 문장 부호 제외)."""
    t = "".join(c for c in text if c.isalnum() or c == " ")
    return [w[i:i + 2] for w in t.split() for i in range(max(1, len(w) - 1))]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.len.mean()
        df = Counter(w for d in self.docs for w in d)
        n = len(texts)
        self.idf = {w: math.log(1 + (n - f + .5) / (f + .5)) for w, f in df.items()}

    def scores(self, query):
        s = np.zeros(len(self.docs))
        for w in set(tokens(query)):
            if w not in self.idf: continue
            tf = np.array([d.get(w, 0) for d in self.docs], dtype=float)
            s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len / self.avg))
        return s

    def search(self, query, k=5):
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return top, s[top]
