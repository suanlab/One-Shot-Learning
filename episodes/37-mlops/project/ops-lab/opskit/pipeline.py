"""재학습 정책 시뮬레이션: 한 달씩 지나며, 언제 · 어떤 데이터로 다시 학습할지."""
import numpy as np

from churn import FEATURES
from . import model as M, drift as Dr


def simulate(hist, policy="never", start=3, window=3, label_delay=1, psi_thr=.25, auc_drop=.05, params=None):
    """month = start ~ 마지막: 그달 고객을 예측하고 AUC를 잼.
    정답(해지 여부)은 label_delay달 뒤에야 알 수 있으므로, 학습 · 판단에는 그 전 달까지만 씀.
    policy: 'never'(처음 한 번만) · 'monthly'(매달 최근 window달로) · 'triggered'(드리프트나 성능 하락 때만)
    → dict(month, auc, retrained, reason)"""
    months = sorted(hist["month"].unique())
    get = lambda ms: hist[hist["month"].isin(list(ms))]                         # noqa: E731
    train_ms = range(start - window, start)
    mdl = M.fit(get(train_ms), params)
    ref = get(train_ms)
    base_auc = M.evaluate(mdl, get([start - 1]))["auc"]
    out = dict(month=[], auc=[], retrained=[], reason=[])
    for m in [x for x in months if x >= start]:
        known = m - label_delay                                                 # 정답을 아는 마지막 달
        reason = ""
        if policy == "monthly" and m > start:
            reason = "정기"
        elif policy == "triggered" and m > start:
            seen = get([known])
            psi_max = max(Dr.psi(ref[f], seen[f]) for f in FEATURES)
            auc_seen = M.evaluate(mdl, seen)["auc"]
            if psi_max > psi_thr: reason = f"PSI {psi_max:.2f}"
            elif auc_seen < base_auc - auc_drop: reason = f"AUC {auc_seen:.3f}"
        if reason:
            train_ms = range(known - window + 1, known + 1)
            mdl, ref = M.fit(get(train_ms), params), get(train_ms)
            base_auc = M.evaluate(mdl, get([known]))["auc"]
        out["month"].append(m); out["auc"].append(M.evaluate(mdl, get([m]))["auc"])
        out["retrained"].append(bool(reason)); out["reason"].append(reason)
    return out
