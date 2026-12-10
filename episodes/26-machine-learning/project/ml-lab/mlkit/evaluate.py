"""모델 비교(교차 검증) · 튜닝 · 최종 평가 · 해석."""
import time

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate

from cars import add_features, clean, make_raw, split, to_object
from .models import MODELS, make_model

SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}


def load(seed: int = 25):
    """가상 매물 → 정리 → 피처 → 학습 · 평가 나누기"""
    df, _ = clean(make_raw(seed=seed))
    Xtr, Xte, ytr, yte = split(add_features(df))
    return to_object(Xtr), to_object(Xte), ytr.astype(float), yte.astype(float)


def compare(X, y, names=None, folds: int = 5) -> pd.DataFrame:
    """모델마다 같은 5겹 교차 검증 → 평균 MAE · RMSE · R² · 걸린 시간"""
    cv = KFold(folds, shuffle=True, random_state=26)
    rows = []
    for name in names or MODELS:
        t0 = time.perf_counter()
        r = cross_validate(make_model(name), X, y, cv=cv, scoring=SCORING)
        rows.append({"모델": name, "MAE": -r["test_MAE"].mean(), "RMSE": -r["test_RMSE"].mean(),
                     "R2": r["test_R2"].mean(), "R2 흔들림": r["test_R2"].std(), "초": time.perf_counter() - t0})
    return pd.DataFrame(rows).set_index("모델").round(3).sort_values("MAE")


SPACES = {
    "CatBoost": {
        "regressor__model__learning_rate": [.03, .05, .08, .12],
        "regressor__model__iterations": [500, 800, 1200],
        "regressor__model__depth": [4, 5, 6, 8],
        "regressor__model__l2_leaf_reg": [1, 3, 5, 10],
    },
    "LightGBM": {
        "regressor__model__learning_rate": [.02, .03, .05, .08],
        "regressor__model__n_estimators": [300, 600, 900],
        "regressor__model__num_leaves": [7, 15, 31, 63],
        "regressor__model__min_child_samples": [5, 10, 20, 40],
        "regressor__model__reg_lambda": [0, .1, 1.0, 5.0],
    },
}


def tune(X, y, name: str = "CatBoost", n_iter: int = 12, seed: int = 26):
    """비교에서 가장 좋았던 모델(기본: CatBoost)의 하이퍼파라미터를 무작위 탐색 (학습 데이터 안의 교차 검증으로)"""
    search = RandomizedSearchCV(make_model(name, n_jobs=1), SPACES[name], n_iter=n_iter,
                                cv=KFold(5, shuffle=True, random_state=seed),
                                scoring="neg_mean_absolute_error", random_state=seed, n_jobs=-1)
    search.fit(X, y)
    return search


def final_report(model, X, y) -> dict:
    """평가 데이터로 딱 한 번: MAE · RMSE · R² · MAPE"""
    p = model.predict(X)
    return {"MAE": mean_absolute_error(y, p), "RMSE": root_mean_squared_error(y, p),
            "R2": r2_score(y, p), "MAPE": mean_absolute_percentage_error(y, p)}


def importance(model, X, y, n_repeats: int = 5, seed: int = 26) -> pd.Series:
    """열 하나를 섞었을 때 MAE가 얼마나 나빠지나 (원래 열 단위)"""
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=seed, scoring="neg_mean_absolute_error", n_jobs=-1)
    return pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)


def errors(y, p) -> pd.DataFrame:
    e = pd.DataFrame({"실제": y, "예측": p})
    e["오차"] = e["예측"] - e["실제"]
    e["오차율"] = e["오차"] / e["실제"]
    return e
