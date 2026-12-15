import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from churn import make_month, make_history, data_hash, FEATURES
from opskit import model as M, drift as Dr, serve as Sv, checks as Ck, pipeline as Pl


def test_data_is_reproducible_and_drifts():
    a, b = make_month(0, 500), make_month(0, 500)
    assert data_hash(a) == data_hash(b)                          # 같은 달 · 같은 seed → 같은 지문
    c = a.copy(); c.loc[0, "fee"] += 1
    assert data_hash(c) != data_hash(a)                          # 한 칸만 바뀌어도 다른 지문
    assert make_month(7, 2000)["fee"].mean() > make_month(1, 2000)["fee"].mean() + 8   # 요금 인상
    assert all(ok for _, ok, _ in Ck.data_checks(make_month(0, 2000)))


def test_psi_detects_shift_and_ignores_same():
    r = np.random.default_rng(0)
    x = r.normal(0, 1, 5000)
    assert Dr.psi(x, r.normal(0, 1, 5000)) < .05
    assert Dr.psi(x, r.normal(1, 1, 5000)) > .25


def test_model_serving_and_behavior():
    d = make_history(range(3), 1500)
    mdl = M.fit(d)
    ev = M.evaluate(mdl, make_month(3, 1500))
    assert ev["auc"] > .68
    assert all(v >= need for _, v, need in Ck.behavior_tests(mdl, d, n=200))
    svc = Sv.Predictor(mdl, "t")
    good = {f: 1 for f in FEATURES}; good.update(age=30, fee=50.0, usage=10.0)
    assert svc.predict([good])["ok"]
    bad = dict(good, fee="x"); del bad["app"]
    res = svc.predict([bad])
    assert not res["ok"] and len(res["errors"]) == 2


def test_retraining_helps_after_concept_drift():
    d = make_history(range(12), 1500)
    never = Pl.simulate(d, "never")["auc"]
    monthly = Pl.simulate(d, "monthly")["auc"]
    assert np.mean(monthly[-2:]) > np.mean(never[-2:]) + .03       # 마지막 두 달: 다시 학습한 쪽이 나음
