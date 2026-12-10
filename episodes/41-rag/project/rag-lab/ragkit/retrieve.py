"""검색기 묶음: BM25 · 벡터 · 하이브리드(RRF) · 다시 순위 매기기."""
import numpy as np

from .bm25 import BM25
from .index import FlatIndex


def rrf(rankings, k=60):
    """순위 융합(Reciprocal Rank Fusion): 여러 검색 결과의 순위 r마다 1/(k + r)을 더함."""
    score = {}
    for ranking in rankings:
        for r, i in enumerate(ranking):
            score[int(i)] = score.get(int(i), 0) + 1 / (k + r + 1)
    return sorted(score, key=lambda i: -score[i])


class Retriever:
    def __init__(self, chunks, encoder):
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]
        self.bm25 = BM25(self.texts)
        self.enc = encoder
        self.index = FlatIndex(encoder.encode(self.texts))

    def search(self, q, k=5, method="hybrid", pool=20, reranker=None):
        if method == "bm25": return list(self.bm25.search(q, k)[0])
        if method == "dense": return list(self.index.search(self.enc.encode([q])[0], k)[0])
        cand = rrf([self.bm25.search(q, pool)[0], self.index.search(self.enc.encode([q])[0], pool)[0]])
        if method == "rerank" and reranker is not None:
            cand = reranker.rerank(q, cand[:pool], self)
        return cand[:k]
