"""이상 탐지: 이동 z-점수, 예측 잔차 z-점수, 정밀도 · 재현율."""
import numpy as np
import pandas as pd


def rolling_zscore(series, window=168, thr=3.5):
    s = pd.Series(series)
    mu = s.rolling(window, min_periods=24).median().shift(1)
    mad = (s - mu).abs().rolling(window, min_periods=24).median().shift(1) * 1.4826 + 1e-8
    z = ((s - mu) / mad).fillna(0).to_numpy()
    return z, np.abs(z) > thr


def residual_zscore(y, pred, window=168, thr=4.0):
    r = pd.Series(np.asarray(y) - np.asarray(pred))
    scale = r.abs().rolling(window, min_periods=24).median().shift(1).bfill() * 1.4826 + 1e-8
    z = (r / scale).to_numpy()
    return z, np.abs(z) > thr


def precision_recall(flag, truth):
    """사건 단위: 이상 구간(연속된 1) 하나에 경보가 하나라도 걸리면 찾은 것."""
    flag, truth = np.asarray(flag, bool), np.asarray(truth, bool)
    tp_pts = (flag & truth).sum()
    precision = tp_pts / max(flag.sum(), 1)
    edges = np.flatnonzero(np.diff(np.r_[0, truth.astype(int), 0]))
    events = list(zip(edges[::2], edges[1::2]))
    found = sum(flag[a:b].any() for a, b in events)
    return float(precision), found / max(len(events), 1), len(events)
