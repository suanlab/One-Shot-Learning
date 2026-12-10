"""추천 모델: 인기도 · 콘텐츠 · 이웃(kNN) · 행렬 분해 · BPR · 두 타워 · SASRec(순서)."""
import random
import time

import numpy as np
import torch
from torch import nn


def set_seed(seed=32):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def popularity_scores(X):
    """모든 사용자에게 같은 점수: 많이 본 영화일수록 높음."""
    pop = np.asarray(X.sum(0)).ravel()
    return np.tile(pop, (X.shape[0], 1)).astype(float)


def content_scores(X, item_feat):
    """사용자 프로필 = 본 영화 특징의 평균 → 영화 특징과의 코사인."""
    F = item_feat / (np.linalg.norm(item_feat, axis=1, keepdims=True) + 1e-9)
    prof = X @ F
    prof = prof / (np.linalg.norm(prof, axis=1, keepdims=True) + 1e-9)
    return prof @ F.T


class ItemKNN:
    """영화끼리 코사인 유사도(같이 본 사람이 많을수록 비슷) → 내가 본 영화와 비슷한 영화."""

    def __init__(self, k=50, shrink=10):
        self.k, self.shrink = k, shrink

    def fit(self, X):
        A = X.T.tocsr().astype(float)
        norms = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel())
        S = (A @ A.T).toarray()
        S = S / (np.outer(norms, norms) + self.shrink)
        np.fill_diagonal(S, 0)
        if self.k:
            thr = -np.sort(-S, axis=1)[:, self.k - 1:self.k]
            S = np.where(S >= thr, S, 0)
        self.S = S
        return self

    def scores(self, X):
        return np.asarray(X @ self.S)


class UserKNN:
    """나와 비슷한 사용자(코사인)들이 본 영화."""

    def __init__(self, k=50):
        self.k = k

    def fit(self, X):
        A = X.astype(float).toarray()
        n = np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
        S = (A / n) @ (A / n).T
        np.fill_diagonal(S, 0)
        thr = -np.sort(-S, axis=1)[:, self.k - 1:self.k]
        self.S, self.A = np.where(S >= thr, S, 0), A
        return self

    def scores(self, X=None):
        return self.S @ self.A


class MF(nn.Module):
    """별점 ≈ 전체 평균 + 사용자 편향 + 영화 편향 + 사용자 벡터 · 영화 벡터."""

    def __init__(self, n_users, n_items, dim=16, mu=3.5):
        super().__init__()
        self.P, self.Q = nn.Embedding(n_users, dim), nn.Embedding(n_items, dim)
        self.bu, self.bi = nn.Embedding(n_users, 1), nn.Embedding(n_items, 1)
        for e in (self.P, self.Q):
            nn.init.normal_(e.weight, 0, .05)
        for e in (self.bu, self.bi):
            nn.init.zeros_(e.weight)
        self.mu = mu

    def forward(self, u, i):
        return self.mu + self.bu(u)[:, 0] + self.bi(i)[:, 0] + (self.P(u) * self.Q(i)).sum(1)

    def all_scores(self):
        with torch.no_grad():
            return (self.P.weight @ self.Q.weight.T + self.bi.weight.T + self.bu.weight).numpy()


def train_mf(model, u, i, r, *, epochs=30, lr=1e-2, wd=1e-4, batch=1024, val=None):
    u, i, r = (torch.as_tensor(np.array(x)) for x in (u, i, r))
    r = r.float()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, t0 = [], time.perf_counter()
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(r)).split(batch):
            pred = model(u[b], i[b])
            reg = wd * (model.P(u[b]).pow(2).sum(1) + model.Q(i[b]).pow(2).sum(1)).mean()
            loss = (pred - r[b]).pow(2).mean() + reg
            opt.zero_grad(); loss.backward(); opt.step()
        if val is not None:
            with torch.no_grad():
                vu, vi, vr = map(torch.as_tensor, val)
                hist.append(float(((model(vu, vi) - vr.float()) ** 2).mean().sqrt()))
    return {"val_rmse": hist, "seconds": time.perf_counter() - t0}


class BPR(nn.Module):
    """암묵적 피드백: 본 영화 점수 > 안 본 영화 점수가 되도록 (쌍 비교)."""

    def __init__(self, n_users, n_items, dim=32):
        super().__init__()
        self.P, self.Q = nn.Embedding(n_users, dim), nn.Embedding(n_items, dim)
        self.bi = nn.Embedding(n_items, 1)
        nn.init.normal_(self.P.weight, 0, .05); nn.init.normal_(self.Q.weight, 0, .05); nn.init.zeros_(self.bi.weight)

    def score(self, u, i):
        return (self.P(u) * self.Q(i)).sum(-1) + self.bi(i)[..., 0]

    def all_scores(self):
        with torch.no_grad():
            return (self.P.weight @ self.Q.weight.T + self.bi.weight.T).numpy()


def train_bpr(model, u, i, n_items, seen, *, epochs=30, lr=5e-3, wd=1e-5, batch=1024, seed=32):
    g = np.random.default_rng(seed)
    u, i = np.asarray(u), np.asarray(i)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    hist, t0 = [], time.perf_counter()
    for _ in range(epochs):
        j = g.integers(0, n_items, len(u))
        bad = seen[u, j]
        while bad.any():                                                     # 본 영화가 뽑히면 다시
            j[bad] = g.integers(0, n_items, bad.sum()); bad = seen[u, j]
        tot = 0.0
        for b in torch.randperm(len(u)).split(batch):
            bu, bi, bj = (torch.as_tensor(x[b.numpy()]) for x in (u, i, j))
            loss = -nn.functional.logsigmoid(model.score(bu, bi) - model.score(bu, bj)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        hist.append(tot / len(u))
    return {"loss": hist, "seconds": time.perf_counter() - t0}


class TwoTower(nn.Module):
    """사용자 타워(최근 본 영화들의 평균 + 사용자 id) · 영화 타워(영화 id + 장르) → 같은 공간의 벡터, 내적이 점수."""

    def __init__(self, n_users, n_items, item_feat, dim=32):
        super().__init__()
        self.item_id = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.user_id = nn.Embedding(n_users, dim)
        self.register_buffer("feat", torch.tensor(item_feat, dtype=torch.float32))
        self.item_mlp = nn.Sequential(nn.Linear(dim + item_feat.shape[1], 64), nn.ReLU(), nn.Linear(64, dim))
        self.item_bias = nn.Parameter(torch.zeros(n_items))                   # 인기도 (배치 안 부정 예가 깎는 몫을 되돌림)
        self.user_mlp = nn.Sequential(nn.Linear(2 * dim, 64), nn.ReLU(), nn.Linear(64, dim))
        self.n_items = n_items

    def items(self, idx=None):
        idx = torch.arange(self.n_items) if idx is None else idx
        return nn.functional.normalize(self.item_mlp(torch.cat([self.item_id(idx), self.feat[idx]], -1)), dim=-1)

    def users(self, u, hist):
        h = self.item_id(hist)                                                # (B, L, d), 빈칸 = n_items
        mask = (hist != self.n_items).float()[..., None]
        h = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return nn.functional.normalize(self.user_mlp(torch.cat([self.user_id(u), h], -1)), dim=-1)


def _pad_hist(hists, L, pad):
    out = np.full((len(hists), L), pad)
    for k, h in enumerate(hists):
        h = h[-L:]
        if len(h):
            out[k, -len(h):] = h
    return torch.as_tensor(out)


def train_two_tower(model, hists, *, epochs=20, L=20, lr=3e-3, batch=256, temp=.1, seed=32):
    """각 사용자 시청 기록의 (앞부분 → 다음 영화) 쌍으로, 배치 안의 다른 영화를 부정 예로 쓰는 대조 학습."""
    g = np.random.default_rng(seed)
    pairs = [(u, h[:t], h[t]) for u, h in enumerate(hists) for t in range(1, len(h))]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, t0 = [], time.perf_counter()
    for _ in range(epochs):
        g.shuffle(pairs); tot = 0.0
        for s in range(0, len(pairs), batch):
            b = pairs[s:s + batch]
            u = torch.as_tensor([p[0] for p in b]); H = _pad_hist([p[1] for p in b], L, model.n_items)
            pos = torch.as_tensor([p[2] for p in b])
            logits = model.users(u, H) @ model.items(pos).T / temp + model.item_bias[pos][None]
            loss = nn.functional.cross_entropy(logits, torch.arange(len(b)))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        hist.append(tot / len(pairs))
    return {"loss": hist, "seconds": time.perf_counter() - t0}


def two_tower_scores(model, hists, L=20):
    model.eval()
    with torch.no_grad():
        U = model.users(torch.arange(len(hists)), _pad_hist(hists, L, model.n_items))
        return (U @ model.items().T / .1 + model.item_bias[None]).numpy()


class SASRec(nn.Module):
    """순서를 보는 추천: 최근 본 영화 L개를 트랜스포머(인과 마스크)로 읽고 다음 영화를 맞힘."""

    def __init__(self, n_items, dim=48, L=20, heads=2, layers=2, p=.2):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.pos = nn.Embedding(L, dim)
        nn.init.normal_(self.item.weight, 0, .05); nn.init.normal_(self.pos.weight, 0, .05)
        with torch.no_grad():
            self.item.weight[n_items].zero_()
        enc = nn.TransformerEncoderLayer(dim, heads, 2 * dim, p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.n_items, self.L = n_items, L
        self.register_buffer("causal", torch.triu(torch.ones(L, L, dtype=torch.bool), 1))

    def forward(self, seq):                                                   # (B, L) → (B, L, d)
        h = self.item(seq) + self.pos.weight[None]
        h = self.enc(h, mask=self.causal)                                    # 앞쪽 빈칸(0 벡터 + 위치)은 그대로 둠
        return self.norm(h)

    def logits(self, h):
        return h @ self.item.weight[:self.n_items].T


def train_sasrec(model, hists, *, epochs=30, lr=2e-3, batch=128, seed=32):
    g = np.random.default_rng(seed)
    L, pad = model.L, model.n_items
    seqs = [h for h in hists if len(h) >= 2]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, t0 = [], time.perf_counter()
    for _ in range(epochs):
        model.train(); idx = g.permutation(len(seqs)); tot = n = 0
        for s in range(0, len(idx), batch):
            b = [seqs[k] for k in idx[s:s + batch]]
            X = _pad_hist([h[:-1] for h in b], L, pad); Y = _pad_hist([h[1:] for h in b], L, pad)
            out = model.logits(model(X))
            m = Y != pad
            loss = nn.functional.cross_entropy(out[m], Y[m])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * int(m.sum()); n += int(m.sum())
        hist.append(tot / n)
    return {"loss": hist, "seconds": time.perf_counter() - t0}


def sasrec_scores(model, hists):
    model.eval()
    with torch.no_grad():
        h = model(_pad_hist(hists, model.L, model.n_items))[:, -1]
        return model.logits(h).numpy()
