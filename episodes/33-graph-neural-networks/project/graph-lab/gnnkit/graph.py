"""그래프 다루기: 인접 행렬 · 정규화 · 중심성 · 최단 경로 · 라벨 전파 · 랜덤 워크 임베딩."""
from collections import deque

import numpy as np
import scipy.sparse as sp
import torch


def adjacency(edges, n):
    """무방향 간선 목록 → 대칭 희소 인접 행렬 (CSR)."""
    e = np.asarray(edges)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32)
    return A.tocsr()


def gcn_norm(A, self_loops=True):
    """D^-1/2 (A + I) D^-1/2 (GCN의 대칭 정규화)."""
    if self_loops:
        A = A + sp.eye(A.shape[0], dtype=np.float32)
    d = np.asarray(A.sum(1)).ravel()
    s = sp.diags(1 / np.sqrt(np.maximum(d, 1e-12)))
    return (s @ A @ s).tocsr().astype(np.float32)


def row_norm(A):
    """D^-1 A (이웃 평균)."""
    d = np.asarray(A.sum(1)).ravel()
    return (sp.diags(1 / np.maximum(d, 1)) @ A).tocsr().astype(np.float32)


def to_torch(A):
    A = A.tocoo()
    return torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data, A.shape, dtype=torch.float32).coalesce()


def edge_index(A, self_loops=False):
    """희소 행렬 → (2, E) 텐서 (보내는 노드, 받는 노드). self_loops=True면 자기 자신도 이웃으로."""
    if self_loops:
        A = A + sp.eye(A.shape[0], dtype=np.float32)
    A = A.tocoo()
    return torch.tensor(np.vstack([A.col, A.row]), dtype=torch.long)


def pagerank(A, d=.85, iters=100):
    n = A.shape[0]
    P = row_norm(A).T.tocsr()
    r = np.full(n, 1 / n)
    for _ in range(iters):
        r = (1 - d) / n + d * (P @ r)
    return r / r.sum()


def bfs(A, s):
    """s에서 모든 노드까지 최단 거리 (도달 못 하면 -1)."""
    A = A.tocsr()
    dist = np.full(A.shape[0], -1)
    dist[s] = 0
    q = deque([s])
    while q:
        u = q.popleft()
        for v in A.indices[A.indptr[u]:A.indptr[u + 1]]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def label_propagation(A, y, train_idx, k, alpha=.9, iters=50):
    """정답을 아는 노드에서 이웃으로 라벨을 퍼뜨리기 (특징 없이 연결만 사용)."""
    S = gcn_norm(A, self_loops=False)
    Y0 = np.zeros((A.shape[0], k))
    Y0[train_idx, y[train_idx]] = 1
    F = Y0.copy()
    for _ in range(iters):
        F = alpha * (S @ F) + (1 - alpha) * Y0
    return F


def random_walks(A, walks=10, length=20, seed=0):
    A = A.tocsr()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(walks):
        for s in rng.permutation(A.shape[0]):
            w = [s]
            for _ in range(length - 1):
                nb = A.indices[A.indptr[w[-1]]:A.indptr[w[-1] + 1]]
                if len(nb) == 0: break
                w.append(int(rng.choice(nb)))
            out.append(w)
    return out


def walk_embedding(A, dim=32, window=5, walks=10, length=20, seed=0):
    """DeepWalk 흉내: 랜덤 워크에서 함께 나온 횟수 → PPMI → SVD (word2vec과 같은 목표를 행렬로)."""
    n = A.shape[0]
    rows, cols = [], []
    for w in random_walks(A, walks, length, seed):
        for i, u in enumerate(w):
            for v in w[max(0, i - window):i]:
                rows += [u, v]; cols += [v, u]
    C = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    tot = C.sum()
    r = np.asarray(C.sum(1)).ravel()
    C = C.tocoo()
    pmi = np.log(np.maximum(C.data * tot / (r[C.row] * r[C.col]), 1e-12))
    M = sp.coo_matrix((np.maximum(pmi, 0), (C.row, C.col)), shape=(n, n)).tocsr()
    U, s, _ = sp.linalg.svds(M, k=dim, random_state=seed)
    return (U * np.sqrt(s)).astype(np.float32)


def spectral(A, k=3):
    """정규화 Laplacian의 작은 고유벡터 k개 (첫 번째 상수 벡터 제외)."""
    n = A.shape[0]
    L = sp.eye(n) - gcn_norm(A, self_loops=False)
    vals, vecs = np.linalg.eigh(L.toarray())
    return vals, vecs[:, 1:k + 1]
