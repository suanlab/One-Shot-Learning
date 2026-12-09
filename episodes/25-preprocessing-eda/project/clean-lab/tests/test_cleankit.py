"""정리 규칙이 의도대로 동작하는지, 정답(심기 전 데이터)과 맞는지 확인합니다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cleankit import (add_features, clean, make_raw, make_truth, parse_date, parse_km, parse_price, preprocessor,  # noqa: E402
                      split, to_object, validate)


@pytest.fixture(scope="module")
def cleaned():
    return clean(make_raw())


def test_parsers():
    assert parse_km("52,300km") == 52300 and parse_km("5.2만km") == 52000 and parse_km("52300") == 52300
    assert parse_km(None) != parse_km(None)                # NaN
    assert parse_price("1,850") == 1850 and parse_price("18,500,000") == 1850 and np.isnan(parse_price("문의"))
    d = parse_date(pd.Series(["2026-03-05", "2026.03.05", "2026년 3월 5일"]))
    assert d.nunique() == 1 and d.iloc[0] == pd.Timestamp("2026-03-05")


def test_duplicates_removed(cleaned):
    df, log = cleaned
    assert len(df) == len(make_truth())                    # 심은 중복 78행이 모두 빠짐
    assert df["매물번호"].is_unique


def test_categories_unified(cleaned):
    df, _ = cleaned
    assert set(df["제조사"].unique()) == set(make_truth()["제조사"].unique())
    assert df["연료"].notna().all() and df["지역"].notna().all()


def test_matches_truth(cleaned):
    df, _ = cleaned
    t = make_truth().set_index("매물번호")
    m = df.set_index("매물번호").join(t, rsuffix="_정답")
    ok_km = m["주행거리"].notna()
    assert (np.abs(m.loc[ok_km, "주행거리"] - m.loc[ok_km, "주행거리_정답"]) <= 500).mean() > .98   # 「5.2만km」는 반올림됨
    ok_p = m["가격"].notna()
    assert np.allclose(m.loc[ok_p, "가격"], m.loc[ok_p, "가격_정답"])
    assert (m["제조사"].astype(str) == m["제조사_정답"]).all()


def test_outliers_become_missing(cleaned):
    df, _ = cleaned
    assert df["연식"].dropna().between(1990, 2026).all()
    assert df["주행거리"].dropna().between(0, 1_000_000).all()
    assert (df["가격"].dropna() >= 10).all()


def test_validate_passes_clean_and_catches_raw(cleaned):
    df, _ = cleaned
    assert validate(df)["통과"].all()
    broken = df.copy()
    broken.loc[0, "가격"] = 1
    assert not validate(broken).set_index("검사").loc["가격 10 ~ 5만 (만 원)", "통과"]


def test_pipeline_fits_on_train_only(cleaned):
    df, _ = cleaned
    Xtr, Xte, ytr, yte = split(add_features(df))
    ct = preprocessor()
    A, B = ct.fit_transform(to_object(Xtr)), ct.transform(to_object(Xte))
    assert A.isna().sum().sum() == 0 and B.isna().sum().sum() == 0
    assert list(A.columns) == list(B.columns)
    assert abs(A["주행거리"].mean()) < 1e-9                 # 학습 데이터 기준으로 평균 0
    assert abs(B["주행거리"].mean()) > 1e-6                 # 평가 데이터는 그 기준으로 바꾸기만 함
