"""추천 지표: 이미 본 영화는 빼고 전체 영화를 순위 매겨 HR · NDCG · MRR."""
import numpy as np


def topk(scores, seen, k=10):
    s = np.where(seen, -np.inf, scores)
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(s, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)


def rank_metrics(scores, seen, test, k=10):
    """scores: (사용자, 영화), seen: 학습에서 본 것(True면 제외), test: 사용자마다 정답 영화 1개 (없으면 -1)."""
    users = np.flatnonzero(test >= 0)
    s = np.where(seen[users], -np.inf, scores[users])
    target = s[np.arange(len(users)), test[users]]
    rank = (s > target[:, None]).sum(1)                                     # 0 = 1등
    hit = rank < k
    return {"HR@%d" % k: float(hit.mean()),
            "NDCG@%d" % k: float(np.where(hit, 1 / np.log2(rank + 2), 0).mean()),
            "MRR": float((1 / (rank + 1)).mean())}


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def coverage(recs, n_items):
    return len(np.unique(recs)) / n_items


def novelty(recs, pop):
    """추천한 영화의 평균 「놀라움」: -log2(인기 비율). 클수록 덜 뻔한 추천."""
    p = pop / pop.sum()
    return float(-np.log2(p[recs]).mean())


def intra_list_diversity(recs, vecs):
    """추천 목록 안 영화끼리의 평균 (1 - 코사인 유사도)."""
    v = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
    out = []
    for r in recs:
        S = v[r] @ v[r].T
        n = len(r)
        out.append(1 - (S.sum() - n) / (n * (n - 1)))
    return float(np.mean(out))
