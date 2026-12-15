"""Optuna로 하이퍼파라미터 탐색: 격자 · 무작위 · TPE(Bayes 최적화) · 가지치기(나쁜 시도 일찍 멈추기)."""
import time

import numpy as np
import optuna
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from churn import FEATURES

optuna.logging.set_verbosity(optuna.logging.WARNING)
GRID = {"learning_rate": [0.01, 0.03, 0.1, 0.3, 0.6], "max_depth": [2, 3, 4, 6, 8, 12]}   # 5 × 6 = 30칸


def _space(trial):
    return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.6, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 300, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10, log=True)}


def objective(tr, va, prune=False, steps=(50, 100, 150, 200)):
    """한 번의 시도: 설정을 뽑아 학습하고 검증 AUC를 돌려줌. 50그루마다 중간 점수를 알려 가지치기."""
    Xtr, ytr, Xva, yva = tr[FEATURES], tr["churn"], va[FEATURES], va["churn"]

    def f(trial):
        p = _space(trial) if not isinstance(trial.study.sampler, optuna.samplers.GridSampler) else \
            {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.6), "max_depth": trial.suggest_int("max_depth", 2, 12)}
        m = HistGradientBoostingClassifier(**p, max_iter=steps[0], warm_start=True, random_state=0)
        for k, n in enumerate(steps):
            m.set_params(max_iter=n); m.fit(Xtr, ytr)
            auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
            if prune:
                trial.report(auc, k)
                if trial.should_prune(): raise optuna.TrialPruned()
        trial.set_user_attr("trees", n)
        return auc
    return f


def run_study(tr, va, sampler="tpe", n_trials=30, seed=0, prune=False):
    """→ (study, 걸린 초). sampler: 'grid' · 'random' · 'tpe'."""
    s = {"grid": lambda: optuna.samplers.GridSampler(GRID, seed=seed),
         "random": lambda: optuna.samplers.RandomSampler(seed=seed),
         "tpe": lambda: optuna.samplers.TPESampler(seed=seed, n_startup_trials=8)}[sampler]()
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0) if prune else optuna.pruners.NopPruner()
    study = optuna.create_study(direction="maximize", sampler=s, pruner=pruner)
    t0 = time.time()
    study.optimize(objective(tr, va, prune), n_trials=n_trials)
    return study, time.time() - t0


def best_so_far(study):
    v = [t.value if t.value is not None else -np.inf for t in study.trials]
    return np.maximum.accumulate(v)
