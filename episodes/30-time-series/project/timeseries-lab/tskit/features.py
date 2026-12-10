"""머신러닝용 특징: 매일 자정에 다음 24시간을 예측한다고 가정하고(day-ahead), 자정 전까지 관측한 값만 씁니다."""
import numpy as np
import pandas as pd


def day_ahead_features(df, target="demand"):
    y = df[target]
    X = pd.DataFrame(index=df.index)
    X["hour"] = df.index.hour
    X["dow"] = df.index.dayofweek
    X["month"] = df.index.month
    X["holiday"] = df["holiday"]
    X["temp"] = df["temp"]                                   # 기온은 예보값을 안다고 가정
    for lag in (24, 48, 72, 168, 336):
        X[f"lag_{lag}"] = y.shift(lag)
    X["roll24_mean"] = y.shift(24).rolling(24).mean()
    X["roll168_mean"] = y.shift(24).rolling(168).mean()
    X["same_hour_week_mean"] = (y.shift(168) + y.shift(336)) / 2
    day = df.index.normalize()
    X["origin"] = y.shift(1).where(df.index.hour == 0).groupby(day).transform("first")      # 예측 시점(전날 23시)의 값
    X["origin_day_mean"] = y.shift(1).rolling(24).mean().where(df.index.hour == 0).groupby(day).transform("first")
    return X


INPUTS = ["demand", "temp", "holiday", "hour_sin", "hour_cos"]


def window_inputs(df):
    """신경망 입력 채널 (시간, 5): 수요 · 기온 · 공휴일 · 시각(sin · cos)."""
    h = df.index.hour.to_numpy()
    return np.c_[df["demand"], df["temp"], df["holiday"], np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)].astype(float)
