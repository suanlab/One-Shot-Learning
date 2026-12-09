"""정리한 데이터가 약속을 지키는지 검사합니다 (작은 「데이터 계약」).

규칙 하나가 한 줄입니다. 새 데이터가 들어올 때마다 돌려, 문제가 생기면 분석 전에 알아차립니다.
"""
import pandas as pd

from .data import BRANDS, COLORS, FUELS, NOW, REGIONS, SEGMENTS

RULES = [
    ("매물번호가 겹치지 않음", lambda d: ~d["매물번호"].duplicated(keep=False)),
    ("연식 1990 ~ 2026", lambda d: d["연식"].isna() | d["연식"].between(1990, NOW.year)),
    ("주행거리 0 ~ 100만 km", lambda d: d["주행거리"].isna() | d["주행거리"].between(0, 1_000_000)),
    ("가격 10 ~ 5만 (만 원)", lambda d: d["가격"].isna() | d["가격"].between(10, 50_000)),
    ("등록일이 오늘 이전", lambda d: d["등록일"].isna() | (d["등록일"] <= NOW)),
    ("제조사가 정한 목록 안", lambda d: d["제조사"].isin(list(BRANDS))),
    ("차급이 정한 목록 안", lambda d: d["차급"].isin(list(SEGMENTS))),
    ("연료가 정한 목록 안", lambda d: d["연료"].isin(list(FUELS))),
    ("색상이 목록 안이거나 비어 있음", lambda d: d["색상"].isna() | d["색상"].isin(list(COLORS))),
    ("지역이 정한 목록 안", lambda d: d["지역"].isin(list(REGIONS))),
]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, rule in RULES:
        ok = rule(df).fillna(False).astype(bool)
        rows.append({"검사": name, "위반": int((~ok).sum()), "통과": bool(ok.all())})
    return pd.DataFrame(rows)
