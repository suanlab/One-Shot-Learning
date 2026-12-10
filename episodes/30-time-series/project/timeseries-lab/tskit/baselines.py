"""기준선 예측과 롤링 백테스트."""
import numpy as np


def naive(history, H):
    return np.repeat(np.asarray(history)[-1], H)


def seasonal_naive(history, H, m=24):
    h = np.asarray(history)
    return np.array([h[-m + (i % m)] for i in range(H)])


def mean_forecast(history, H, window=None):
    h = np.asarray(history)
    h = h[-window:] if window else h
    return np.repeat(h.mean(), H)


def drift(history, H):
    h = np.asarray(history)
    slope = (h[-1] - h[0]) / (len(h) - 1)
    return h[-1] + slope * np.arange(1, H + 1)


def backtest(fn, series, start, H=24, step=24):
    """롤링 원점 백테스트: start부터 step칸씩 옮기며, 그때까지의 과거만 보고 H칸을 예측."""
    s = np.asarray(series)
    ys, ps = [], []
    for t in range(start, len(s) - H + 1, step):
        ps.append(fn(s[:t], H)); ys.append(s[t:t + H])
    return np.array(ys), np.array(ps)
