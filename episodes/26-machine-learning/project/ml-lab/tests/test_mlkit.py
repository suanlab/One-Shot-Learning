"""모델 비교 · 학습 · 저장 · 예측이 의도대로 동작하는지 확인합니다."""
import sys
from pathlib import Path

import joblib
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlkit import compare, final_report, importance, load, make_model  # noqa: E402
import main  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return load()


def test_split_has_no_overlap(data):
    Xtr, Xte, ytr, yte = data
    assert set(Xtr["매물번호"]).isdisjoint(Xte["매물번호"])
    assert len(Xtr) > 4 * len(Xte) * .9


def test_models_beat_baseline(data):
    Xtr, _, ytr, _ = data
    r = compare(Xtr, ytr, names=["중앙값으로 찍기", "선형 회귀", "Boosting", "XGBoost", "LightGBM", "CatBoost"], folds=3)
    for m in ("Boosting", "XGBoost", "LightGBM", "CatBoost"):
        assert r.loc[m, "MAE"] < r.loc["선형 회귀", "MAE"] < r.loc["중앙값으로 찍기", "MAE"]
        assert r.loc[m, "R2"] > .9


def test_final_report_and_importance(data):
    Xtr, Xte, ytr, yte = data
    m = make_model("Boosting").fit(Xtr, ytr)
    rep = final_report(m, Xte, yte)
    assert rep["R2"] > .9 and rep["MAPE"] < .2
    imp = importance(m, Xte.head(200), yte.head(200), n_repeats=2)
    assert imp.index[0] in ("차령", "연식", "차급", "주행거리", "제조사")


def test_save_and_predict(tmp_path, data):
    Xtr, _, ytr, _ = data
    m = make_model("릿지").fit(Xtr, ytr)
    joblib.dump(m, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    new = loaded.predict(main.one_car(year=2024, km=10000))[0]
    old = loaded.predict(main.one_car(year=2014, km=180000))[0]
    assert new > old > 0
