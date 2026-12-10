"""지저분한 매물 데이터를 규칙대로 정리합니다. 단계마다 몇 행이 바뀌었는지 기록을 남깁니다.

결측값 채우기 · 인코딩 · 스케일링은 여기서 하지 않습니다. 그것은 학습/평가로 나눈 뒤
학습 데이터로만 정해야 하므로 features.py의 파이프라인이 맡습니다.
"""
import re

import numpy as np
import pandas as pd

from .data import BRANDS, COLORS, FUELS, NOW, REGIONS

TRANSMISSION = {"자동": ["자동", "오토", "A/T"], "수동": ["수동", "M/T"]}


def build_map(groups: dict) -> dict:
    """{표준 이름: [변형들]} → {변형(소문자 · 공백 없음): 표준 이름}"""
    out = {}
    for std, variants in groups.items():
        for v in [std, *variants]:
            out[re.sub(r"\s+", "", str(v)).lower()] = std
    return out


BRAND_MAP = build_map({b: v[2] for b, v in BRANDS.items()})
FUEL_MAP, COLOR_MAP, REGION_MAP, TRANS_MAP = map(build_map, (FUELS, COLORS, REGIONS, TRANSMISSION))


def unify(s: pd.Series, mapping: dict) -> pd.Series:
    """표기를 표준 이름으로. 표에 없는 값은 결측으로 두고 따로 확인합니다."""
    key = s.astype("string").str.replace(r"\s+", "", regex=True).str.lower()
    return key.map(mapping)


def parse_km(s) -> float:
    """'52,300km' · '5.2만km' · '52300' → 52300.0, 읽을 수 없으면 NaN"""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    t = str(s).replace(",", "").replace(" ", "").lower().removesuffix("km")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(만)?", t)
    if not m:
        return np.nan
    return float(m.group(1)) * (10000 if m.group(2) else 1)


def parse_price(s) -> float:
    """'1,850' · '18,500,000'(원) · '문의' → 만 원 단위 숫자"""
    if s is None:
        return np.nan
    t = str(s).replace(",", "").strip()
    if not t.replace(".", "", 1).isdigit():
        return np.nan
    v = float(t)
    return v / 10000 if v >= 100000 else v          # 10만 이상이면 「원」으로 적은 것으로 봄


def parse_date(s: pd.Series) -> pd.Series:
    """'2026-03-05' · '2026.03.05' · '2026년 3월 5일'을 모두 날짜로"""
    t = s.astype("string").str.replace(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일", r"\1-\2-\3", regex=True)
    t = t.str.replace(".", "-", regex=False)
    return pd.to_datetime(t, format="%Y-%m-%d", errors="coerce")


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """정리된 표와 정리 기록(단계 · 바뀐 행 수 · 설명)을 돌려줍니다."""
    log = []
    df = raw.copy()
    note = lambda step, n, why: log.append({"단계": step, "행 수": int(n), "설명": why})

    obj = df.select_dtypes(include=["object", "string"]).columns
    before = df[obj].astype("string")
    df[obj] = before.apply(lambda c: c.str.strip())
    note("앞뒤 공백", (before != df[obj].astype("string")).any(axis=1).sum(), "' 현대' → '현대', '준중형 ' → '준중형'")

    n = len(df); df = df.drop_duplicates()
    note("완전 중복", n - len(df), "모든 열이 같은 행 지우기")
    n = len(df); df = df.sort_values("매물번호").drop_duplicates(subset=[c for c in df.columns if c != "매물번호"])
    note("다시 올린 매물", n - len(df), "매물번호만 다른 행 지우기 (번호가 작은 것을 남김)")

    for col, mp in [("제조사", BRAND_MAP), ("연료", FUEL_MAP), ("색상", COLOR_MAP), ("지역", REGION_MAP), ("변속기", TRANS_MAP)]:
        new = unify(df[col], mp)
        changed = (new.astype("string") != df[col].astype("string")) & df[col].notna()
        df[col] = new
        note(f"{col} 표기", changed.sum(), f"표기 변형 → {', '.join(list(dict.fromkeys(mp.values()))[:4])} …")

    km = df["주행거리"].map(parse_km)
    bad = km.notna() & ((km < 0) | (km > 1_000_000))
    note("주행거리 숫자로", df["주행거리"].notna().sum(), "'5.2만km' → 52000, '52,300km' → 52300")
    note("주행거리 이상값", bad.sum(), "음수 · 100만 km 넘음 → 결측으로")
    df["주행거리"] = km.mask(bad)

    yr = pd.to_numeric(df["연식"], errors="coerce")
    bad = (yr < 1990) | (yr > NOW.year)
    note("연식 이상값", bad.sum(), f"1990 ~ {NOW.year} 밖 → 결측으로")
    df["연식"] = yr.mask(bad).astype("Int64")

    df["등록일"] = parse_date(df["등록일"])
    note("등록일 형식", df["등록일"].notna().sum(), "세 가지 형식 → 날짜형")

    p = df["가격"].map(parse_price)
    note("가격 단위", (pd.to_numeric(df["가격"].str.replace(",", ""), errors="coerce") >= 100000).sum(), "원 → 만 원")
    bad = p < 10
    note("가격 이상값 · 문의", (bad | p.isna()).sum(), "'문의' · 10만 원 미만 → 결측으로")
    df["가격"] = p.mask(bad)

    for c in ["제조사", "차급", "연료", "변속기", "색상", "지역", "사고이력", "판매자"]:
        df[c] = df[c].astype("category")
    return df.reset_index(drop=True), pd.DataFrame(log)
