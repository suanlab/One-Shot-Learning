"""가상 시간별 전력 수요 데이터 (실제 데이터 아님).

수요(GW) = 추세 + 하루 모양(출근 · 저녁 봉우리) + 주말 · 공휴일 감소 + 기온 효과(난방 · 냉방, U자)
          + AR(1) 잡음 + (선택) 이상치(급등 · 정전성 급락).
"""
import numpy as np
import pandas as pd

# 날짜가 매년 같은 공휴일 (설 · 추석처럼 음력인 날은 단순화를 위해 뺐습니다)
HOLIDAYS = ["01-01", "03-01", "05-05", "06-06", "08-15", "10-03", "10-09", "12-25"]


def _daily_shape(hour, weekend):
    h = np.asarray(hour, dtype=float)
    base = (-np.cos(2 * np.pi * (h - 4) / 24) * 4.0                      # 새벽 4시가 가장 낮음
            + 3.2 * np.exp(-((h - 10.5) / 2.2) ** 2)                    # 오전 봉우리
            + 2.6 * np.exp(-((h - 19.5) / 2.0) ** 2))                   # 저녁 봉우리
    return np.where(weekend, base * .55, base)


def make_demand(days=730, start="2025-01-01", seed=30, anomalies=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="h", name="time")
    n = len(idx)
    t_day = np.arange(n) / 24
    hour, dow, doy = idx.hour.to_numpy(), idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()
    holiday = np.isin(idx.strftime("%m-%d"), HOLIDAYS)
    off = (dow >= 5) | holiday
    # 기온: 연 주기 + 하루 주기 + 며칠씩 이어지는 날씨 흐름(AR)
    w = np.zeros(n)
    e = rng.normal(0, .35, n)
    for i in range(1, n):
        w[i] = .995 * w[i - 1] + e[i]
    temp = 13 - 13 * np.cos(2 * np.pi * (doy - 20) / 365) + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + w * .8
    # 수요
    trend = 62 + .006 * t_day                                            # 해마다 약 2 GW씩 증가
    level = np.where(off, -6.5, 0.0)
    weather = .032 * (temp - 17) ** 2                                    # 춥거나 더우면 증가
    noise = np.zeros(n)
    z = rng.normal(0, .55, n)
    for i in range(1, n):
        noise[i] = .8 * noise[i - 1] + z[i]
    y = trend + _daily_shape(hour, off) + level + weather + noise
    flag = np.zeros(n, dtype=int)
    if anomalies:
        starts = rng.choice(np.arange(24 * 30, n - 24), size=14, replace=False)
        for k, s in enumerate(starts):
            ln = int(rng.integers(2, 6))
            if k % 2 == 0:
                y[s:s + ln] *= 1.22                                      # 급등 (설비 시험 · 이벤트)
            else:
                y[s:s + ln] *= .62                                       # 급락 (정전 · 계측 오류)
            flag[s:s + ln] = 1
    return pd.DataFrame({"demand": y.round(3), "temp": temp.round(2), "holiday": holiday.astype(int), "anomaly": flag}, index=idx)


def make_toy(n=240, seed=0, trend=.05, season=12, amp=2.0, noise=.6):
    """설명용 짧은 시계열: 추세 + 계절 + 잡음."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return pd.Series(10 + trend * t + amp * np.sin(2 * np.pi * t / season) + rng.normal(0, noise, n),
                     index=pd.date_range("2020-01-01", periods=n, freq="MS"), name="value")
