import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rectools as rt  # noqa: E402
from movies import make_interactions  # noqa: E402


def test_data_and_split():
    df, items, truth = make_interactions(n_users=60, n_items=80)
    tr, va, te = rt.leave_last_out(df)
    assert len(te) == 60 and len(va) == 60
    last = df.sort_values("t").groupby("user").tail(1).set_index("user")["item"]
    assert (te.set_index("user")["item"] == last.loc[te["user"]].values).all()
    assert df["rating"].between(1, 5).all()


def test_metrics():
    scores = np.array([[.9, .8, .1, .5], [.1, .2, .3, .4]])
    seen = np.array([[True, False, False, False], [False, False, False, False]])
    test = np.array([1, 0])
    m = rt.rank_metrics(scores, seen, test, k=2)
    assert m["HR@2"] == .5                                  # 사용자 0: 1등(본 영화 제외), 사용자 1: 4등
    assert abs(m["MRR"] - (1 + 1 / 4) / 2) < 1e-9
    assert rt.coverage(np.array([[0, 1], [1, 2]]), 4) == .75


def test_knn_and_mmr():
    df, items, truth = make_interactions(n_users=80, n_items=60)
    X = rt.to_matrix(df, 80, 60)
    knn = rt.ItemKNN(k=10).fit(X)
    assert knn.S.shape == (60, 60) and np.allclose(np.diag(knn.S), 0)
    picked = rt.mmr(np.linspace(1, 0, 60), truth["vec"], k=5, lam=.5)
    assert len(set(picked)) == 5


def test_bpr_beats_random():
    df, items, truth = make_interactions(n_users=200, n_items=100)
    tr, va, te = rt.leave_last_out(df)
    seen = rt.seen_mask(tr, 200, 100)
    test = np.full(200, -1); test[te.user] = te.item
    rt.set_seed(0)
    m = rt.BPR(200, 100, dim=16)
    rt.train_bpr(m, tr.user.values, tr.item.values, 100, seen, epochs=15, lr=2e-2)
    assert rt.rank_metrics(m.all_scores(), seen, test)["HR@10"] > .2       # 무작위는 약 0.1
