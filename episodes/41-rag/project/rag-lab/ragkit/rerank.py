"""다시 순위 매기기: 1단계 검색이 가져온 후보 20개를 질문과 함께 다시 채점하는 작은 모델 (로지스틱 회귀).
특징: BM25 점수 · 벡터 유사도 · 1단계 순위 · 질문 속 이름이 조각에 그대로 있는지(질문과 조각을 함께 봐야 알 수 있는 교차 특징)."""
import re

import numpy as np

from .bm25 import BM25


def question_name(q):
    """질문의 첫 낱말에서 조사를 뗀 이름 (「자온은 …」 → 「자온」)."""
    w = q.split()[0]
    return re.sub(r"(은|는|이|가|의)$", "", w)


class Reranker:
    def __init__(self):
        self.w = None

    def features(self, q, cand, retr):
        bm = retr.bm25.scores(q)[cand]
        qv = retr.enc.encode([q])[0]
        de = retr.index.v[cand] @ qv
        name = question_name(q)
        has = np.array([float(name in retr.texts[i]) for i in cand])
        rank = 1 / (1 + np.arange(len(cand)))
        z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
        return np.stack([z(bm), z(de), rank, has, np.ones(len(cand))], 1)

    def fit(self, queries, golds, retr, pool=20, epochs=300, lr=.5):
        X, y = [], []
        for q, g in zip(queries, golds):
            cand = retr.search(q, pool, "hybrid")
            X.append(self.features(q, cand, retr)); y += [float(c in g) for c in cand]
        X, y = np.concatenate(X), np.array(y)
        self.w = np.zeros(X.shape[1])
        for _ in range(epochs):                                       # 로지스틱 회귀 (경사 하강)
            p = 1 / (1 + np.exp(-X @ self.w))
            self.w -= lr * X.T @ (p - y) / len(y)
        return self

    def rerank(self, q, cand, retr):
        s = self.features(q, cand, retr) @ self.w
        return [cand[i] for i in np.argsort(-s)]
