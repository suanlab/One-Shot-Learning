"""중고차 값 예측에 비교할 모델들. 모두 「전처리 → 모델」 파이프라인이고, 값은 로그로 바꿔 학습합니다."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from cars import preprocessor

MODELS = {
    "평균으로 찍기": lambda: DummyRegressor(strategy="median"),
    "선형 회귀": lambda: LinearRegression(),
    "릿지": lambda: Ridge(alpha=1.0),
    "KNN": lambda: KNeighborsRegressor(n_neighbors=10),
    "랜덤 포레스트": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=26),
    "부스팅": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=.08, random_state=26),
    "XGBoost": lambda: XGBRegressor(n_estimators=400, learning_rate=.05, max_depth=5, subsample=.8,
                                    colsample_bytree=.8, n_jobs=2, random_state=26),
    "LightGBM": lambda: LGBMRegressor(n_estimators=400, learning_rate=.05, num_leaves=31, subsample=.8, subsample_freq=1,
                                      colsample_bytree=.8, n_jobs=2, random_state=26, verbose=-1),
}


def make_model(name: str = "부스팅", **params) -> TransformedTargetRegressor:
    """전처리 + 모델을 묶고, 타깃(가격)은 log1p로 학습한 뒤 원래 단위로 되돌립니다."""
    est = MODELS[name]()
    if params:
        est.set_params(**params)
    pipe = Pipeline([("prep", preprocessor()), ("model", est)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
