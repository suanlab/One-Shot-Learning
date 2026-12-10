"""벡터 인덱스: 전부 비교(정확) · IVF(군집으로 나눠 가까운 군집 몇 개만 비교, 근사)."""
import numpy as np


class FlatIndex:
    def __init__(self, vecs):
        self.v = np.asarray(vecs, dtype=np.float32)

    def search(self, q, k=5):
        s = self.v @ q
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        top = top[np.argsort(-s[top])]
        return top, s[top]


class IVFIndex:
    """k-평균으로 벡터를 nlist개 군집에 나눠 두고, 질문과 가까운 군집 nprobe개 안에서만 찾음."""
    def __init__(self, vecs, nlist=32, iters=10, seed=0):
        self.v = np.asarray(vecs, dtype=np.float32)
        rng = np.random.default_rng(seed)
        c = self.v[rng.choice(len(self.v), nlist, replace=False)]
        for _ in range(iters):
            a = np.argmax(self.v @ c.T, 1)
            for j in range(nlist):
                m = self.v[a == j]
                if len(m): c[j] = m.mean(0) / (np.linalg.norm(m.mean(0)) + 1e-9)
        self.c, self.assign = c, np.argmax(self.v @ c.T, 1)
        self.lists = [np.where(self.assign == j)[0] for j in range(nlist)]

    def search(self, q, k=5, nprobe=1):
        near = np.argsort(-(self.c @ q))[:nprobe]
        cand = np.concatenate([self.lists[j] for j in near])
        if len(cand) == 0: return np.array([], int), np.array([])
        s = self.v[cand] @ q
        o = np.argsort(-s)[:k]
        return cand[o], s[o]
