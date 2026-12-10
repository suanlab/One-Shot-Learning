"""재정렬: MMR로 관련성과 다양성의 균형."""
import numpy as np


def mmr(scores, vecs, k=10, lam=.7, pool=50):
    """점수 상위 pool개 중에서, (λ · 관련성 − (1 − λ) · 이미 고른 것과의 최대 유사도)가 큰 것부터 k개."""
    v = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
    cand = list(np.argsort(-scores)[:pool])
    s = (scores[cand] - scores[cand].min()) / (np.ptp(scores[cand]) + 1e-9)
    chosen = []
    while len(chosen) < k:
        if chosen:
            sim = (v[cand] @ v[chosen].T).max(1)
        else:
            sim = np.zeros(len(cand))
        j = int(np.argmax(lam * s - (1 - lam) * sim))
        chosen.append(cand.pop(j)); s = np.delete(s, j)
    return np.array(chosen)
