"""모델 만들기 · 학습 · 평가: 설정(params) 사전 하나가 모델 하나를 정합니다."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn import FEATURES

DEFAULT = {"algo": "hgb", "learning_rate": 0.05, "max_depth": 3, "max_iter": 150, "min_samples_leaf": 20,
           "l2_regularization": 0.0, "max_leaf_nodes": 31, "C": 1.0, "n_estimators": 200, "seed": 0}


def build(params):
    p = {**DEFAULT, **params}
    if p["algo"] == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=1000))
    if p["algo"] == "rf":
        return RandomForestClassifier(n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
                                      min_samples_leaf=int(p["min_samples_leaf"]), random_state=int(p["seed"]), n_jobs=2)
    return HistGradientBoostingClassifier(learning_rate=p["learning_rate"], max_depth=int(p["max_depth"]),
                                          max_iter=int(p["max_iter"]), min_samples_leaf=int(p["min_samples_leaf"]),
                                          l2_regularization=p["l2_regularization"], max_leaf_nodes=int(p["max_leaf_nodes"]),
                                          random_state=int(p["seed"]))


def fit(df, params=None):
    return build(params or {}).fit(df[FEATURES], df["churn"])


def proba(model, df):
    return model.predict_proba(df[FEATURES])[:, 1]


def evaluate(model, df):
    """AUC(순서를 잘 매기나) · 로그 손실 · 브라이어(확률이 맞나) · 예측 해지율 vs 실제 해지율."""
    p = np.clip(proba(model, df), 1e-6, 1 - 1e-6)
    y = df["churn"].to_numpy()
    return {"auc": roc_auc_score(y, p), "logloss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "pred_rate": float(p.mean()), "true_rate": float(y.mean())}
