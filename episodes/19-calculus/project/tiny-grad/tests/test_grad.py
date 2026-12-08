import math

import pytest

from tgrad import Value
from tgrad.nn import MLP, mse
from tgrad.numgrad import derivative, gradient
from tgrad.optim import SGD, Adam, gradient_descent


def test_basic_rules():
    x = Value(3.0)
    y = x * x + 2 * x + 1          # 2x + 2 = 8
    y.backward()
    assert y.data == 16 and x.grad == pytest.approx(8)


def test_power_div_sub():
    x = Value(2.0)
    y = 1 / x - x ** 3             # -1/x² - 3x² = -12.25
    y.backward()
    assert x.grad == pytest.approx(-12.25)


@pytest.mark.parametrize("name", ["exp", "log", "tanh", "sigmoid", "relu"])
def test_unary_matches_numeric(name):
    f_v = lambda v: getattr(v, name)()                         # noqa: E731
    f_n = {"exp": math.exp, "log": math.log, "tanh": math.tanh,
           "sigmoid": lambda t: 1 / (1 + math.exp(-t)), "relu": lambda t: max(0.0, t)}[name]
    x = Value(0.7)
    f_v(x).backward()
    assert x.grad == pytest.approx(derivative(f_n, 0.7), rel=1e-6)


def test_chain_rule_and_shared_node():
    x = Value(0.5)
    y = (x * x).tanh() * x         # x가 두 길로 쓰임: 기울기를 더해야 함
    y.backward()
    num = derivative(lambda t: math.tanh(t * t) * t, 0.5)
    assert x.grad == pytest.approx(num, rel=1e-6)


def test_gradient_of_two_inputs():
    a, b = Value(1.5), Value(-2.0)
    out = (a * b + a ** 2).exp() / 10
    out.backward()
    num = gradient(lambda v: math.exp(v[0] * v[1] + v[0] ** 2) / 10, [1.5, -2.0])
    assert [a.grad, b.grad] == pytest.approx(num, rel=1e-6)


def test_backward_resets_grads():
    x = Value(2.0)
    y = x * x
    y.backward()
    y.backward()
    assert x.grad == pytest.approx(4)


def test_gradient_descent_finds_minimum():
    path = gradient_descent(lambda p: [2 * (p[0] - 3), 4 * (p[1] + 1)], [0.0, 0.0], lr=0.1, steps=100)
    assert path[-1] == pytest.approx([3, -1], abs=1e-4)


def test_too_big_learning_rate_diverges():
    path = gradient_descent(lambda p: [2 * p[0]], [1.0], lr=1.1, steps=30)
    assert abs(path[-1][0]) > 10


@pytest.mark.parametrize("opt_cls,kw", [(SGD, dict(lr=0.2)), (Adam, dict(lr=0.05))])
def test_mlp_learns_xor(opt_cls, kw):
    X, Y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]
    net = MLP([2, 8, 1])
    opt = opt_cls(net.parameters(), **kw)
    for _ in range(300):
        loss = mse([net(x) for x in X], Y)
        loss.backward()
        opt.step()
    assert loss.data < 0.01
    assert [round(net(x).data) for x in X] == Y
