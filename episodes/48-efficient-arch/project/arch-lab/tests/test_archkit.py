import torch

import archkit as ak


def test_mqar():
    X, Y = ak.mqar(10, pairs=4, seed=0)
    assert X.shape == (10, 16) and (Y != -100).sum() == 40
    k, v = X[0, 0:8:2].tolist(), X[0, 1:8:2].tolist()
    for t in range(8, 16, 2): assert Y[0, t].item() == v[k.index(X[0, t].item())]


def test_mixers_causal():
    """모든 토큰 믹서는 뒤쪽 토큰을 바꿔도 앞쪽 출력이 그대로여야 함."""
    x = torch.randn(1, 12, 64)
    for k, f in ak.MIXERS.items():
        m = f(64).eval(); y1 = m(x); x2 = x.clone(); x2[:, 8:] = torch.randn(1, 4, 64); y2 = m(x2)
        assert torch.allclose(y1[:, :8], y2[:, :8], atol=1e-5), k


def test_net_and_moe():
    X, Y, O = ak.mix_ops(16)
    m = ak.Net(["어텐션", "선택적 SSM"], moe=True)
    assert m(X).shape == (16, 3, ak.VOCAB) and float(m.aux()) > 0
    h = ak.train(m, X, Y, steps=2, bs=8, aux=.01); assert len(h["loss"]) >= 1


def test_linear_attention_matches_recurrence():
    m = ak.MIXERS["선형 어텐션"](64).eval(); x = torch.randn(1, 6, 64)
    full = m(x)
    for t in range(1, 7): assert torch.allclose(m(x[:, :t])[:, -1], full[:, t - 1], atol=1e-5)
