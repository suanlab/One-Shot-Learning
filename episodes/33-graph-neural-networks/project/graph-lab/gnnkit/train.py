"""학습 루프: 노드 분류 · 이웃 샘플링 미니배치 · 그래프 분류 · 링크 예측."""
import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def accuracy(logits, y, idx):
    return float((logits[idx].argmax(1) == y[idx]).float().mean())


def train_node(model, inputs, y, tr, va, epochs=200, lr=1e-2, wd=5e-4, patience=50):
    """전체 그래프로 학습, 검증 정확도가 가장 좋았던 가중치로 되돌림."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    y = torch.as_tensor(y)
    best, best_state, wait, hist = -1, None, 0, dict(loss=[], train=[], val=[])
    t0 = time.time()
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        out = model(*inputs)
        loss = F.cross_entropy(out[tr], y[tr])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(*inputs)
        a_tr, a_va = accuracy(out, y, tr), accuracy(out, y, va)
        hist["loss"].append(loss.item()); hist["train"].append(a_tr); hist["val"].append(a_va)
        if a_va > best:
            best, best_state, wait = a_va, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_state); model.eval()
    hist["seconds"] = time.time() - t0
    return hist


def predict(model, inputs):
    model.eval()
    with torch.no_grad():
        return model(*inputs)


# ---------------------------------------------------------------- 이웃 샘플링 (GraphSAGE 미니배치)
def sample_blocks(A, targets, fanouts=(10, 5), rng=None):
    """목표 노드에서 거꾸로 1홉 · 2홉 이웃을 fanout개씩 뽑아 계산 블록을 만듦."""
    rng = rng or np.random.default_rng()
    A = A.tocsr()
    layers = [np.asarray(targets)]
    blocks = []
    for f in fanouts:
        dst = layers[-1]
        src_nodes, e_src, e_dst = list(dst), [], []
        pos = {int(u): i for i, u in enumerate(dst)}
        for j, u in enumerate(dst):
            nb = A.indices[A.indptr[u]:A.indptr[u + 1]]
            if len(nb) > f: nb = rng.choice(nb, f, replace=False)
            for v in nb:
                v = int(v)
                if v not in pos:
                    pos[v] = len(src_nodes); src_nodes.append(v)
                e_src.append(pos[v]); e_dst.append(j)
        blocks.append((torch.tensor([e_src, e_dst], dtype=torch.long), len(dst)))
        layers.append(np.array(src_nodes))
    # 2홉 쪽부터 계산하므로 뒤집음
    return layers[-1], blocks[::-1]


def train_sage_minibatch(model, x, A, y, tr, va, epochs=60, batch=64, fanouts=(10, 5), lr=1e-2, wd=5e-4, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    y = torch.as_tensor(y)
    x = torch.as_tensor(x)
    hist = dict(loss=[], val=[], nodes=[])
    best, best_state = -1, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // batch)):
            nodes, blocks = sample_blocks(A, b, fanouts, rng)
            hist["nodes"].append(len(nodes))
            opt.zero_grad()
            loss = F.cross_entropy(model(x[nodes], None, blocks), y[b])
            loss.backward(); opt.step()
        hist["loss"].append(loss.item())
        acc = sage_eval(model, x, A, y, va, fanouts, rng)
        hist["val"].append(acc)
        if acc > best: best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); model.eval()
    hist["seconds"] = time.time() - t0
    return hist


def sage_eval(model, x, A, y, idx, fanouts=(10, 5), rng=None):
    model.eval()
    nodes, blocks = sample_blocks(A, idx, fanouts, rng)
    with torch.no_grad():
        out = model(torch.as_tensor(x)[nodes], None, blocks)
    return float((out.argmax(1) == torch.as_tensor(y)[idx]).float().mean())


# ---------------------------------------------------------------- 그래프 분류
def collate(graphs):
    atoms, src, dst, batch, off = [], [], [], [], 0
    for g_i, g in enumerate(graphs):
        a, e = g["atoms"], g["edges"]
        atoms.append(torch.as_tensor(a))
        src += list(e[:, 0] + off) + list(e[:, 1] + off)
        dst += list(e[:, 1] + off) + list(e[:, 0] + off)
        batch.append(torch.full((len(a),), g_i))
        off += len(a)
    return torch.cat(atoms), torch.tensor([src, dst]), torch.cat(batch), len(graphs)


def train_graph(model, graphs, y, tr, va, epochs=60, batch=32, lr=5e-3, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y = torch.as_tensor(y)
    hist = dict(loss=[], val=[])
    best, best_state = -1, None
    t0 = time.time()
    for ep in range(epochs):
        model.train(); tot = 0
        for b in np.array_split(rng.permutation(tr), len(tr) // batch):
            opt.zero_grad()
            loss = F.cross_entropy(model(*collate([graphs[i] for i in b])), y[b])
            loss.backward(); opt.step(); tot += loss.item() * len(b)
        hist["loss"].append(tot / len(tr))
        acc = graph_accuracy(model, graphs, y, va)
        hist["val"].append(acc)
        if acc > best: best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); model.eval()
    hist["seconds"] = time.time() - t0
    return hist


def graph_predict(model, graphs, idx):
    model.eval()
    with torch.no_grad():
        return model(*collate([graphs[i] for i in idx])).softmax(1)[:, 1].numpy()


def graph_accuracy(model, graphs, y, idx):
    return float(((graph_predict(model, graphs, idx) > .5) == np.asarray(y)[idx]).mean())


# ---------------------------------------------------------------- 링크 예측
def split_edges(edges, n, frac_val=.05, frac_test=.1, seed=0):
    """간선 일부를 숨겨 평가용으로, 같은 수의 「연결 안 된 쌍」을 부정 예로."""
    rng = np.random.default_rng(seed)
    e = rng.permutation(edges)
    nv, nt = int(len(e) * frac_val), int(len(e) * frac_test)
    va, te, tr = e[:nv], e[nv:nv + nt], e[nv + nt:]
    exist = set(map(tuple, np.sort(edges, 1)))

    def neg(m):
        out = set()
        while len(out) < m:
            a, b = sorted(rng.choice(n, 2, replace=False))
            if (a, b) not in exist and (a, b) not in out: out.add((a, b))
        return np.array(sorted(out))
    return tr, (va, neg(nv)), (te, neg(nt))


def train_gae(model, x, A_hat, tr_edges, n, val, epochs=200, lr=1e-2, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x = torch.as_tensor(x)
    pos = torch.as_tensor(tr_edges)
    hist = dict(loss=[], val=[])
    best, best_state = -1, None
    t0 = time.time()
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        z = model.encode(x, A_hat)
        negs = torch.as_tensor(rng.integers(0, n, (len(pos), 2)))
        lp, ln = model.decode(z, pos), model.decode(z, negs)
        loss = F.binary_cross_entropy_with_logits(torch.cat([lp, ln]), torch.cat([torch.ones(len(lp)), torch.zeros(len(ln))]))
        loss.backward(); opt.step()
        hist["loss"].append(loss.item())
        auc = link_auc(model, x, A_hat, *val)
        hist["val"].append(auc)
        if auc > best: best, best_state = auc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); model.eval()
    hist["seconds"] = time.time() - t0
    return hist


def link_scores(model, x, A_hat, pairs):
    model.eval()
    with torch.no_grad():
        z = model.encode(torch.as_tensor(x), A_hat)
        return model.decode(z, torch.as_tensor(pairs)).numpy()


def link_auc(model, x, A_hat, pos, neg):
    s = np.concatenate([link_scores(model, x, A_hat, pos), link_scores(model, x, A_hat, neg)])
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], s))
