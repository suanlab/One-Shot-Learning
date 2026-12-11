"""학습 루프와 평가: CLIP · VQA · 캡셔너 · 글 → 그림."""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n - bs + 1, bs)]


def train_clip(model, X, T, epochs=8, bs=128, lr=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    X, T = torch.as_tensor(X), torch.as_tensor(T)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    hist, t0 = dict(loss=[], temp=[]), time.time()
    for _ in range(epochs):
        model.train()
        for b in _batches(len(X), bs, rng):
            loss, _ = model(X[b], T[b])
            opt.zero_grad(); loss.backward(); opt.step()
            hist["loss"].append(loss.item())
        hist["temp"].append(float(1 / model.logit_scale.exp().item()))
    model.eval()
    hist["seconds"] = time.time() - t0
    return hist


@torch.no_grad()
def embed(model, X=None, T=None, bs=512):
    model.eval()
    if X is not None:
        return torch.cat([model.encode_image(torch.as_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()
    return torch.cat([model.encode_text(torch.as_tensor(T[i:i + bs])) for i in range(0, len(T), bs)]).numpy()


def recall_at_k(sim, ks=(1, 5, 10)):
    """sim (질의 N, 후보 N): 대각선이 정답 → 정답이 상위 k 안에 든 비율."""
    rank = (sim > np.diag(sim)[:, None]).sum(1)
    return {f"R@{k}": float(np.mean(rank < k)) for k in ks}


def train_classifier(model, inputs, y, idx_tr, idx_va, epochs=10, bs=128, lr=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    inputs = [torch.as_tensor(a) for a in inputs]; y = torch.as_tensor(y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    hist, t0 = dict(loss=[], val=[]), time.time()
    for _ in range(epochs):
        model.train()
        for b in _batches(len(idx_tr), bs, rng):
            j = idx_tr[b]
            loss = F.cross_entropy(model(*[a[j] for a in inputs]), y[j])
            opt.zero_grad(); loss.backward(); opt.step(); hist["loss"].append(loss.item())
        hist["val"].append(accuracy(model, inputs, y, idx_va))
    hist["seconds"] = time.time() - t0
    return hist


@torch.no_grad()
def predict(model, inputs, idx, bs=512):
    model.eval()
    inputs = [torch.as_tensor(a) for a in inputs]
    return torch.cat([model(*[a[idx[i:i + bs]] for a in inputs]).argmax(-1) for i in range(0, len(idx), bs)]).numpy()


def accuracy(model, inputs, y, idx):
    return float((predict(model, inputs, idx) == np.asarray(y)[idx]).mean())


def train_captioner(model, X, C, epochs=10, bs=128, lr=1e-3, seed=0):
    """C: (N, L) = <s> 단어들 </s> 패딩. 입력은 앞부분, 정답은 한 칸 뒤 (다음 단어 맞히기)."""
    rng = np.random.default_rng(seed)
    X, C = torch.as_tensor(X), torch.as_tensor(C)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    hist, t0 = dict(loss=[]), time.time()
    for _ in range(epochs):
        model.train()
        for b in _batches(len(X), bs, rng):
            logits = model(X[b], C[b, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), C[b, 1:].reshape(-1), ignore_index=0)
            opt.zero_grad(); loss.backward(); opt.step(); hist["loss"].append(loss.item())
    model.eval()
    hist["seconds"] = time.time() - t0
    return hist


def train_t2i(model, Z, X, epochs=20, bs=128, lr=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    Z, X = torch.as_tensor(Z), torch.as_tensor(X)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, t0 = dict(loss=[]), time.time()
    for _ in range(epochs):
        model.train()
        for b in _batches(len(X), bs, rng):
            loss = F.mse_loss(model(Z[b]), X[b])
            opt.zero_grad(); loss.backward(); opt.step()
        hist["loss"].append(loss.item())
    model.eval()
    hist["seconds"] = time.time() - t0
    return hist


def train_vlm(model, X, S, A, epochs=6, bs=128, lr=1e-3, seed=0):
    """S: (N, L) = <s> 질문 답 답… </s> · A: (N, L) 손실을 줄 자리(답 부분)만 True. 얼린 매개변수(가져온 그림 인코더)는 건너뜀."""
    rng = np.random.default_rng(seed)
    X, S, A = torch.as_tensor(X), torch.as_tensor(S), torch.as_tensor(A)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=.01)
    hist, t0 = dict(loss=[]), time.time()
    for _ in range(epochs):
        model.train()
        for b in _batches(len(X), bs, rng):
            logits = model(X[b], S[b, :-1])
            y = S[b, 1:].masked_fill(~A[b, 1:], -100)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step(); hist["loss"].append(loss.item())
    model.eval()
    hist["seconds"] = time.time() - t0
    return hist
