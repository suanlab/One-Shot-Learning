"""드리프트 감지: 기준 데이터(학습 때)와 지금 데이터의 분포를 특성마다 비교."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(ref, cur, bins=10):
    """PSI(Population Stability Index): 기준의 분위수로 구간을 나눠 비율 차이를 합산.
    관례: 0.1 미만 안정 · 0.1 ~ 0.25 주의 · 0.25 이상 큰 변화."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:                                         # 0/1 같은 범주형 → 값별 비율
        vals = np.union1d(ref, cur)
        a = np.array([(ref == v).mean() for v in vals]); b = np.array([(cur == v).mean() for v in vals])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        a = np.histogram(ref, edges)[0] / len(ref); b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def level(v):
    return "안정" if v < .1 else "주의" if v < .25 else "큰 변화"


def report(ref, cur, features):
    rows = []
    for f in features:
        v = psi(ref[f], cur[f])
        rows.append({"특성": f, "PSI": round(v, 3), "KS p값": float(ks_2samp(ref[f], cur[f]).pvalue), "판정": level(v)})
    return pd.DataFrame(rows)
