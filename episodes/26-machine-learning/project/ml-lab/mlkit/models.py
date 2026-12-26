"""중고차 값 예측에 비교할 모델들. 모두 「전처리 → 모델」 파이프라인이고, 값은 로그로 바꿔 학습합니다."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from cars import CAT, NUM, ORD, preprocessor

class CatBoostCars(RegressorMixin, BaseEstimator):
    """CatBoost를 sklearn 파이프라인 안에서 쓰기 위한 얇은 포장: 글자 열을 범주형 특성으로 알려 줌"""

    def __init__(self, iterations=800, learning_rate=.06, depth=6, l2_leaf_reg=3.0, random_state=26, n_jobs=2):
        self.iterations, self.learning_rate, self.depth = iterations, learning_rate, depth
        self.l2_leaf_reg, self.random_state, self.n_jobs = l2_leaf_reg, random_state, n_jobs

    def fit(self, X, y):
        cats = [i for i, t in enumerate(X.dtypes) if t == object or str(t) in ("str", "string")]
        self.model_ = CatBoostRegressor(iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
                                        l2_leaf_reg=self.l2_leaf_reg, random_seed=self.random_state,
                                        thread_count=self.n_jobs, cat_features=cats, verbose=0, allow_writing_files=False)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


MODELS = {
    "중앙값으로 찍기": lambda: DummyRegressor(strategy="median"),
    "선형 회귀": lambda: LinearRegression(),
    "릿지": lambda: Ridge(alpha=1.0),
    "KNN": lambda: KNeighborsRegressor(n_neighbors=10),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=26),
    "Boosting": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=.08, random_state=26),
    "XGBoost": lambda: XGBRegressor(n_estimators=400, learning_rate=.05, max_depth=5, subsample=.8,
                                    colsample_bytree=.8, n_jobs=2, random_state=26),
    "LightGBM": lambda: LGBMRegressor(n_estimators=400, learning_rate=.05, num_leaves=31, subsample=.8, subsample_freq=1,
                                      colsample_bytree=.8, n_jobs=2, random_state=26, verbose=-1),
    "CatBoost": lambda: CatBoostCars(iterations=800, learning_rate=.06, depth=6),
}


def cat_preprocessor() -> ColumnTransformer:
    """CatBoost용: 숫자는 그대로(결측도 그대로), 범주는 원-핫 없이 글자 그대로 넘김 (CatBoost가 직접 다룸)"""
    cats = SimpleImputer(strategy="constant", fill_value="모름")
    return ColumnTransformer([("num", "passthrough", NUM), ("cat", cats, CAT + ORD)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def make_model(name: str = "Boosting", **params) -> TransformedTargetRegressor:
    """전처리 + 모델을 묶고, 타깃(가격)은 log1p로 학습한 뒤 원래 단위로 되돌립니다."""
    est = MODELS[name]()
    if params:
        est.set_params(**params)
    prep = cat_preprocessor() if name == "CatBoost" else preprocessor()
    pipe = Pipeline([("prep", prep), ("model", est)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
