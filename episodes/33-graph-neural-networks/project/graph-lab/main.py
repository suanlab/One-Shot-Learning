"""graph-lab: 가상 논문 인용망으로 그래프 신경망 실습.

    uv run main.py data             # 가상 인용망 → out/papers.csv · out/citations.csv
    uv run main.py train            # GCN(분야 분류) + GAE(인용 예측) 학습 → out/models.pt
    uv run main.py evaluate         # 분야 분류 정확도: 단어만(MLP) · 연결만(라벨 전파) · GCN
    uv run main.py predict 7        # 논문 7의 분야 예측과 이웃 논문
    uv run main.py cite 7           # 논문 7이 아직 인용하지 않았지만 인용할 만한 논문 5편 (링크 예측)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import gnnkit as gk
from citation import make_citation, planetoid_split, FIELDS

OUT = Path(__file__).parent / "out"


def _setup():
    D = make_citation()
    A = gk.adjacency(D["edges"], D["n"])
    tr, va, te = planetoid_split(D["y"])
    return D, A, tr, va, te


def data():
    OUT.mkdir(exist_ok=True)
    D, A, tr, va, te = _setup()
    pd.DataFrame(dict(paper=range(D["n"]), field=[FIELDS[c] for c in D["y"]], year=D["year"],
                      words=[" ".join(map(str, np.flatnonzero(r))) for r in D["x"]])).to_csv(OUT / "papers.csv", index=False)
    pd.DataFrame(D["edges"], columns=["a", "b"]).to_csv(OUT / "citations.csv", index=False)
    print(f"논문 {D['n']:,}편 · 인용 {len(D['edges']):,}개 · 분야 {D['k']}개 · 정답을 아는 논문 {len(tr)}편 → {OUT}")


def train():
    OUT.mkdir(exist_ok=True)
    D, A, tr, va, te = _setup()
    x = torch.as_tensor(D["x"])
    A_hat = gk.to_torch(gk.gcn_norm(A))
    gk.set_seed(33)
    gcn = gk.GCN(x.shape[1], 64, D["k"])
    h = gk.train_node(gcn, (x, A_hat), D["y"], tr, va)
    gk.set_seed(33)
    e_tr, val, _ = gk.split_edges(D["edges"], D["n"])
    gae = gk.GAE(x.shape[1])
    h2 = gk.train_gae(gae, x, gk.to_torch(gk.gcn_norm(gk.adjacency(e_tr, D["n"]))), e_tr, D["n"], val)
    torch.save({"gcn": gcn.state_dict(), "gae": gae.state_dict()}, OUT / "models.pt")
    print(f"GCN 파라미터 {gk.count_params(gcn):,}개 · GAE 파라미터 {gk.count_params(gae):,}개 · "
          f"{h['seconds'] + h2['seconds']:.0f}초 → {OUT / 'models.pt'}")


def _load(D):
    ck = torch.load(OUT / "models.pt", weights_only=False)
    gcn = gk.GCN(D["x"].shape[1], 64, D["k"]); gcn.load_state_dict(ck["gcn"]); gcn.eval()
    gae = gk.GAE(D["x"].shape[1]); gae.load_state_dict(ck["gae"]); gae.eval()
    return gcn, gae


def evaluate():
    D, A, tr, va, te = _setup()
    gcn, _ = _load(D)
    x, y = torch.as_tensor(D["x"]), torch.as_tensor(D["y"])
    gk.set_seed(33)
    mlp = gk.MLP(x.shape[1], 64, D["k"])
    gk.train_node(mlp, (x,), D["y"], tr, va)
    lp = gk.label_propagation(A, D["y"], tr, D["k"])
    res = pd.Series({"단어만 (MLP)": gk.accuracy(gk.predict(mlp, (x,)), y, te),
                     "연결만 (라벨 전파)": float((lp[te].argmax(1) == D["y"][te]).mean()),
                     "단어 + 연결 (GCN)": gk.accuracy(gk.predict(gcn, (x, gk.to_torch(gk.gcn_norm(A)))), y, te)}).round(3)
    print(f"평가 논문 {len(te)}편의 분야 맞히기 정확도")
    print(res.to_string())
    return res


def predict(paper=7):
    p = int(paper)
    D, A, *_ = _setup()
    gcn, _ = _load(D)
    prob = gcn(torch.as_tensor(D["x"]), gk.to_torch(gk.gcn_norm(A))).softmax(1)[p].detach().numpy()
    nb = A.indices[A.indptr[p]:A.indptr[p + 1]]
    print(f"논문 {p} (실제 분야: {FIELDS[D['y'][p]]}) · 인용으로 이어진 논문 {len(nb)}편: "
          + ", ".join(FIELDS[D["y"][j]] for j in nb[:8]) + (" …" if len(nb) > 8 else ""))
    for c in np.argsort(-prob)[:3]:
        print(f"  {FIELDS[c]:6s} {prob[c]:.1%}")
    return prob


def cite(paper=7, k=5):
    p = int(paper)
    D, A, *_ = _setup()
    _, gae = _load(D)
    z = gae.encode(torch.as_tensor(D["x"]), gk.to_torch(gk.gcn_norm(A))).detach()
    s = (z @ z[p]).numpy()
    s[p] = -np.inf
    s[A.indices[A.indptr[p]:A.indptr[p + 1]]] = -np.inf
    top = np.argsort(-s)[:k]
    print(f"논문 {p} ({FIELDS[D['y'][p]]})이 인용할 만한 논문: " + ", ".join(f"{j} ({FIELDS[D['y'][j]]})" for j in top))
    return top


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["evaluate"]
    {"data": data, "train": train, "evaluate": evaluate, "predict": predict, "cite": cite}[cmd](*args)
