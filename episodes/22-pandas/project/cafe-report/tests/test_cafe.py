"""cafe-report 검사: 정제 결과와 분석 표가 손으로 센 값과 맞는지"""
import pandas as pd
import pytest

from cafe import analyze as A, clean, load


@pytest.fixture(scope="module")
def raw():
    return load.read_orders()


@pytest.fixture(scope="module")
def df(raw):
    orders, _ = clean.clean_orders(raw)
    return clean.enrich(orders, load.read_stores(), load.read_menu())


def test_read_types(raw):
    assert pd.api.types.is_datetime64_any_dtype(raw["ordered_at"])
    assert raw["store_id"].dtype == "category"


def test_clean_removes_duplicates_and_bad_rows(raw):
    out, log = clean.clean_orders(raw)
    assert not out.duplicated().any()
    assert out["qty"].between(1, 10).all() and out["menu_id"].notna().all()
    assert log["원래 행"] - log["중복 제거"] - log["수량 이상 제거"] - log["메뉴 없음 제거"] == log["남은 행"] == len(out)


def test_payment_unified(raw):
    out, _ = clean.clean_orders(raw)
    assert set(out["payment"].dropna().unique()) <= {"카드", "앱", "현금"}


def test_enrich_keeps_rows_and_sales(df, raw):
    out, _ = clean.clean_orders(raw)
    assert len(df) == len(out)
    assert (df["sales"] == df["qty"] * df["price"]).all()
    assert df["store"].notna().all() and df["menu"].notna().all()


def test_by_store_totals(df):
    st = A.by_store(df)
    assert st["sales"].sum() == df["sales"].sum()
    assert st["sales"].is_monotonic_decreasing


def test_monthly_six_months(df):
    m = A.monthly(df)
    assert len(m) == 6 and m.sum() == df["sales"].sum()


def test_pivot_matches_groupby(df):
    hb = A.hour_by_store(df)
    g = df.groupby(["store", "hour"])["qty"].sum()
    store, hour = g.index[0]
    assert hb.loc[store, hour] == g.iloc[0]
    assert hb.to_numpy().sum() == df["qty"].sum()


def test_category_share_rows_sum_to_one(df):
    sh = A.category_share(df)
    assert ((sh.sum(axis=1) - 1).abs() < 0.01).all()
