import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tskit as tk  # noqa: E402
from demand import make_demand  # noqa: E402


def test_data_and_split():
    df = make_demand(days=120)
    assert len(df) == 120 * 24 and df.index.is_monotonic_increasing
    tr, va, te = tk.time_split(df, 20, 20)
    assert tr.index[-1] < va.index[0] and va.index[-1] < te.index[0]
    assert df["anomaly"].sum() > 0


def test_windows_and_metrics():
    a = np.arange(300, dtype=float)
    X, Y = tk.make_windows(a, 168, 24, step=10)
    assert X.shape[1:] == (168, 1) and Y.shape[1] == 24
    assert float(Y[0, 0]) == 168.0                      # 창 바로 다음 값이 첫 정답
    y = np.array([1.0, 2, 3]); p = np.array([1.0, 2, 5])
    assert abs(tk.mae(y, p) - 2 / 3) < 1e-9 and abs(tk.rmse(y, p) - np.sqrt(4 / 3)) < 1e-9
    assert list(tk.seasonal_naive(np.arange(48), 3, 24)) == [24, 25, 26]


def test_models_shapes_and_causal():
    x = torch.randn(4, 168, 5)
    for m in [tk.DLinear(168, 24), tk.PatchTST(168, 24), tk.TCN(5, 24, ch=8), tk.LSTMForecaster(5, 24), tk.MLPForecaster(168, 5, 24)]:
        assert m(x).shape == (4, 24)
    conv = tk.models.CausalConv(1, 1, 3, 4)
    a = torch.randn(1, 1, 50); b = a.clone(); b[..., 30:] += 10
    assert torch.allclose(conv(a)[..., :30], conv(b)[..., :30])          # 미래를 바꿔도 과거 출력은 그대로


def test_dlinear_beats_naive():
    df = make_demand(days=200, anomalies=False)
    A = tk.window_inputs(df)
    sc = tk.Scaler().fit(A[:3600, :1])
    s = sc.transform(A[:, :1])
    Xtr, Ytr = tk.make_windows(s[:3600], 168, 24, step=4)
    Xva, Yva = tk.make_windows(s[3600 - 168:], 168, 24, step=24)
    dl = tk.loaders([(Xtr, Ytr), (Xva, Yva)])
    tk.set_seed(0)
    m = tk.DLinear(168, 24)
    tk.fit(m, dl[0], dl[1], epochs=10)
    p = sc.inverse(tk.predict(m, Xva).numpy()); y = sc.inverse(Yva.numpy())
    naive = sc.inverse(Xva[:, -24:, 0].numpy())
    assert tk.mae(y, p) < tk.mae(y, naive)
