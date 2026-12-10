"""timeseries-lab: 가상 전력 수요로 다음 24시간 예측.

    uv run main.py data       # 가상 시간별 데이터 2년치 → out/demand.csv
    uv run main.py train      # 지난 1주(168시간) → 다음 24시간 예측 모델 학습 · 저장
    uv run main.py backtest   # 평가 60일: 기준선(1주 전 같은 시각) vs 모델
    uv run main.py forecast   # 마지막 1주를 보고 다음 24시간 예측 → out/forecast.csv
    uv run main.py detect     # 이동 z-점수로 이상치 찾기 → 정밀도 · 재현율
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import tskit as tk
from demand import make_demand

OUT = Path(__file__).parent / "out"
L, H = 168, 24


def _prepare(df):
    A_raw = tk.window_inputs(df)
    ntr = len(tk.time_split(df)[0])
    sc = tk.Scaler().fit(A_raw[:ntr, :2])
    A = A_raw.copy()
    A[:, :2] = sc.transform(A_raw[:, :2])
    return A, sc


def _build(name):
    return {"patchtst": lambda: tk.PatchTST(L, H), "dlinear": lambda: tk.DLinear(L, H), "tcn": lambda: tk.TCN(5, H, ch=16),
            "lstm": lambda: tk.LSTMForecaster(5, H, hidden=64), "mlp": lambda: tk.MLPForecaster(L, 5, H)}[name]()


def data():
    OUT.mkdir(exist_ok=True)
    df = make_demand()
    df.to_csv(OUT / "demand.csv")
    print(f"{len(df):,}시간 ({df.index[0]:%Y-%m-%d} ~ {df.index[-1]:%Y-%m-%d}) → {OUT / 'demand.csv'}")
    return df


def train(model="patchtst", epochs=15):
    OUT.mkdir(exist_ok=True)
    df = make_demand()
    tr, va, _ = tk.time_split(df)
    ntr, nva = len(tr), len(va)
    A, sc = _prepare(df)
    Xtr, Ytr = tk.make_windows(A[:ntr], L, H, step=3)
    Xva, Yva = tk.make_windows(A[ntr - L:ntr + nva], L, H, step=24)
    dl = tk.loaders([(Xtr, Ytr), (Xva, Yva)])
    tk.set_seed(30)
    m = _build(model)
    hist = tk.fit(m, dl[0], dl[1], epochs=epochs)
    torch.save({"model": model, "state": m.state_dict(), "mean": sc.mean, "std": sc.std}, OUT / "model.pt")
    print(f"{model}: 파라미터 {tk.count_params(m):,}개 · {len(hist['val'])}번 · {hist['seconds']:.0f}초 → {OUT / 'model.pt'}")
    return m


def _load():
    ck = torch.load(OUT / "model.pt", weights_only=False)
    m = _build(ck["model"])
    m.load_state_dict(ck["state"])
    sc = tk.Scaler(); sc.mean, sc.std = ck["mean"], ck["std"]
    return m, sc


def backtest():
    df = make_demand()
    tr, va, te = tk.time_split(df)
    ntr, nva = len(tr), len(va)
    m, sc = _load()
    A, _ = _prepare(df)
    Xte, Yte = tk.make_windows(A[ntr + nva - L:], L, H, step=24)
    p = sc.inverse(tk.predict(m, Xte).numpy())
    y = df["demand"].to_numpy()
    Yb, Pb = tk.backtest(lambda h, n: tk.seasonal_naive(h, n, 168), y, ntr + nva, H, 24)
    rows = {"1주 전 같은 시각": tk.report(Yb.ravel(), Pb.ravel(), y[:ntr]),
            "모델": tk.report(sc.inverse(Yte.numpy()).ravel(), p.ravel(), y[:ntr])}
    res = pd.DataFrame(rows).T.round(3)
    print(res.to_string())
    return res


def forecast():
    df = make_demand()
    m, sc = _load()
    A, _ = _prepare(df)
    x = torch.tensor(A[-L:], dtype=torch.float32)[None]
    p = sc.inverse(tk.predict(m, x).numpy()[0])
    idx = pd.date_range(df.index[-1] + pd.Timedelta(hours=1), periods=H, freq="h", name="time")
    out = pd.Series(p.round(2), index=idx, name="forecast_gw")
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "forecast.csv")
    print(f"다음 24시간: 최저 {out.min():.1f} GW ({out.idxmin():%H}시) · 최고 {out.max():.1f} GW ({out.idxmax():%H}시) → {OUT / 'forecast.csv'}")
    return out


def detect(thr=3.5):
    df = make_demand()
    z, flag = tk.rolling_zscore(df["demand"].to_numpy(), 168, thr)
    prec, rec, n = tk.precision_recall(flag, df["anomaly"].to_numpy())
    print(f"경보 {flag.sum()}시간 · 정밀도 {prec:.0%} · 이상 사건 {n}개 중 {rec:.0%} 찾음")
    return prec, rec


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["train"]
    {"data": data, "train": train, "backtest": backtest, "forecast": forecast, "detect": detect}[cmd](*args)
