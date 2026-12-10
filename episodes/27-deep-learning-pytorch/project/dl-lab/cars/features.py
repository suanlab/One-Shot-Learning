"""피처 만들기 · 학습/평가 나누기 · 전처리 파이프라인.

채우기 · 인코딩 · 스케일링의 기준값(중앙값, 범주 목록, 평균 · 표준편차)은
**학습 데이터로만** 정합니다. 평가 데이터는 그 기준으로 바꾸기만 합니다 (데이터 누수 막기).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import BRANDS

NUM = ["차령", "주행거리", "연평균주행"]
CAT = ["제조사", "연료", "변속기", "판매자", "사고이력", "지역"]
ORD = ["차급"]
SEG_ORDER = ["경차", "소형", "준중형", "중형", "대형", "SUV"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["차령"] = (out["등록일"].dt.year - out["연식"]).clip(lower=0).astype("Float64")
    out["연평균주행"] = out["주행거리"] / out["차령"].clip(lower=1)
    out["수입차"] = out["제조사"].map({b: v[1] for b, v in BRANDS.items()}).astype(bool)
    out["등록월"] = out["등록일"].dt.month
    return out


def split(df: pd.DataFrame, target: str = "가격", test_size: float = .2, seed: int = 25):
    d = df.dropna(subset=[target])
    X, y = d.drop(columns=[target]), d[target]
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def preprocessor() -> ColumnTransformer:
    """숫자: 중앙값 채우기(+ 비었는지 표시) → 로그 → 표준화, 범주: '모름'으로 채우기 → 원-핫, 차급: 순서 번호"""
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                        FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="모름"),
                        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))
    ordn = make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder(categories=[SEG_ORDER]))
    ct = ColumnTransformer([("num", num, NUM), ("cat", cat, CAT), ("ord", ordn, ORD)], verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def to_object(X: pd.DataFrame) -> pd.DataFrame:
    """category · Int64 열을 sklearn이 다루기 쉬운 object · float로"""
    X = X.copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        elif str(X[c].dtype) in ("Int64", "Float64"):
            X[c] = X[c].astype(float)
    return X
