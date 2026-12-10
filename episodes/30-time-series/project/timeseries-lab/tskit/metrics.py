"""예측 지표."""
import numpy as np


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(np.abs((y - p) / y)) * 100)


def smape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p))) * 100)


def mase(y, p, y_train, m=1):
    """계절 순진 예측(m칸 전 값)의 학습 구간 MAE로 나눈 MAE: 1보다 작으면 순진 예측보다 나음."""
    y_train = np.asarray(y_train)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return mae(y, p) / scale


def report(y, p, y_train=None, m=24):
    r = {"MAE": mae(y, p), "RMSE": rmse(y, p), "MAPE": mape(y, p)}
    if y_train is not None:
        r["MASE"] = mase(y, p, y_train, m)
    return r
