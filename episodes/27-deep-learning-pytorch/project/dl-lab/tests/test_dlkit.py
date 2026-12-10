"""실습이 깨지지 않았는지 확인하는 테스트."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dlkit  # noqa: E402


def test_shapes():
    m = dlkit.MLP(64, (32,), 10)
    assert m(torch.randn(5, 64)).shape == (5, 10)
    tr, va, te, enc = dlkit.car_loaders()
    x_num, x_cat, y = next(iter(tr))
    net = dlkit.CarNet(enc.n_num, enc.cardinalities)
    assert net(x_num, x_cat).shape == y.shape


def test_autograd_matches_hand():
    w = torch.tensor(2.0, requires_grad=True)
    loss = (w * 3 - 4) ** 2          # d/dw = 2 (3w - 4) · 3 = 12
    loss.backward()
    assert w.grad.item() == 12.0


def test_digits_learns():
    dlkit.set_seed(27)
    tr, va, te = dlkit.digits_loaders()
    m = dlkit.MLP(64, (64,), 10)
    before = dlkit.evaluate(m, te, nn.CrossEntropyLoss())["loss"]
    dlkit.fit(m, tr, va, nn.CrossEntropyLoss(), epochs=15, lr=3e-3, patience=5)
    after = dlkit.evaluate(m, te, nn.CrossEntropyLoss())
    assert after["loss"] < before / 3 and after["acc"] > .9


def test_save_load(tmp_path):
    m = dlkit.MLP(64, (16,), 10).eval()
    torch.save(m.state_dict(), tmp_path / "m.pt")
    m2 = dlkit.MLP(64, (16,), 10).eval()
    m2.load_state_dict(torch.load(tmp_path / "m.pt"))
    x = torch.randn(3, 64)
    assert torch.allclose(m(x), m2(x))
