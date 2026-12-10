"""rec-lab: 가상 영화 시청 기록으로 추천하기.

    uv run main.py data             # 가상 데이터 → out/ratings.csv · out/movies.csv
    uv run main.py train            # BPR(취향) + SASRec(순서) 학습 → out/models.pt
    uv run main.py evaluate         # 사용자마다 마지막 1편 맞히기: 인기도 · 아이템 kNN · BPR · SASRec
    uv run main.py recommend 7      # 사용자 7의 최근 시청과 추천 10편
    uv run main.py similar 42       # 영화 42와 비슷한 영화 (아이템 kNN)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import rectools as rt
from movies import make_interactions

OUT = Path(__file__).parent / "out"
U, I = 1000, 500


def _setup():
    df, items, truth = make_interactions(U, I)
    tr, va, te = rt.leave_last_out(df)
    hist = pd.concat([tr, va])
    return df, items, truth, tr, va, te, hist


def data():
    OUT.mkdir(exist_ok=True)
    df, items, *_ = _setup()
    df.to_csv(OUT / "ratings.csv", index=False)
    items.drop(columns=["genres"]).to_csv(OUT / "movies.csv", index=False)
    print(f"사용자 {U:,}명 · 영화 {I}편 · 시청 {len(df):,}건 (빈칸 {1 - len(df) / (U * I):.1%}) → {OUT}")


def train(epochs_bpr=40, epochs_sas=40):
    OUT.mkdir(exist_ok=True)
    df, items, truth, tr, va, te, hist = _setup()
    rt.set_seed(32)
    bpr = rt.BPR(U, I)
    rt.train_bpr(bpr, tr.user.values, tr.item.values, I, rt.seen_mask(tr, U, I), epochs=epochs_bpr, lr=2e-2)
    rt.set_seed(32)
    sas = rt.SASRec(I, dim=32, p=.5)
    h = rt.train_sasrec(sas, rt.histories(tr, U), epochs=epochs_sas, lr=3e-3)
    torch.save({"bpr": bpr.state_dict(), "sasrec": sas.state_dict()}, OUT / "models.pt")
    print(f"BPR 파라미터 {rt.count_params(bpr):,}개 · SASRec 파라미터 {rt.count_params(sas):,}개 · {h['seconds']:.0f}초 → {OUT / 'models.pt'}")


def _load():
    ck = torch.load(OUT / "models.pt", weights_only=False)
    bpr = rt.BPR(U, I); bpr.load_state_dict(ck["bpr"])
    sas = rt.SASRec(I, dim=32, p=.5); sas.load_state_dict(ck["sasrec"])
    return bpr, sas


def evaluate():
    df, items, truth, tr, va, te, hist = _setup()
    bpr, sas = _load()
    X, Xh = rt.to_matrix(tr, U, I), rt.to_matrix(hist, U, I)
    seen = rt.seen_mask(hist, U, I)
    test = np.full(U, -1); test[te.user] = te.item
    rows = {"인기도": rt.popularity_scores(X), "아이템 kNN": rt.ItemKNN().fit(X).scores(Xh),
            "BPR": bpr.all_scores(), "SASRec": rt.sasrec_scores(sas, rt.histories(hist, U))}
    res = pd.DataFrame({k: rt.rank_metrics(v, seen, test) for k, v in rows.items()}).T.round(3)
    print(res.to_string())
    return res


def recommend(user=7, k=10):
    user = int(user)
    df, items, truth, tr, va, te, hist = _setup()
    _, sas = _load()
    H = rt.histories(hist, U)
    seen = rt.seen_mask(hist, U, I)
    rec = rt.topk(rt.sasrec_scores(sas, [H[user]]), seen[[user]], k)[0]
    title = items["title"].to_numpy()
    print(f"사용자 {user}의 최근 시청: " + " → ".join(title[H[user][-5:]]))
    for r, i in enumerate(rec, 1):
        mark = " (다음 편)" if items.at[H[user][-1], "next"] == i else ""
        print(f"{r:2d}. {title[i]}{mark}")
    return rec


def similar(item=42, k=5):
    item = int(item)
    df, items, truth, tr, va, te, hist = _setup()
    knn = rt.ItemKNN().fit(rt.to_matrix(hist, U, I))
    top = np.argsort(-knn.S[item])[:k]
    print(f"「{items.at[item, 'title']}」와 같이 많이 본 영화: " + ", ".join(f"{items.at[j, 'title']} ({knn.S[item, j]:.2f})" for j in top))
    return top


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["evaluate"]
    {"data": data, "train": train, "evaluate": evaluate, "recommend": recommend, "similar": similar}[cmd](*args)
