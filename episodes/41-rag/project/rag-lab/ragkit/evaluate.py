"""평가: 검색(recall@k · MRR) · 답(정답률) · 근거(인용한 문장에 답이 있나)."""
import numpy as np


def recall_at_k(ranked, gold, k):
    return float(np.mean([any(i in g for i in r[:k]) for r, g in zip(ranked, gold)]))


def mrr(ranked, gold):
    out = []
    for r, g in zip(ranked, gold):
        out.append(next((1 / (i + 1) for i, x in enumerate(r) if x in g), 0.0))
    return float(np.mean(out))
