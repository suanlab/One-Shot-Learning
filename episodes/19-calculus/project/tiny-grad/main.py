"""tiny-grad: 나만의 자동 미분

    uv run main.py check   자동 미분 = 수치 미분인지 확인
    uv run main.py xor     작은 신경망으로 XOR 배우기 (SGD vs Adam)
    uv run main.py graph   계산 그래프와 기울기 보기
"""
import math
import sys

from tgrad import Value
from tgrad.nn import MLP, mse
from tgrad.numgrad import derivative
from tgrad.optim import SGD, Adam

XOR_X = [[0, 0], [0, 1], [1, 0], [1, 1]]
XOR_Y = [0, 1, 1, 0]


def cmd_check():
    def f(x):                      # Value로 계산 (자동 미분)
        return (x ** 2 + 1).log() * x.tanh()

    def f_num(x):                  # 보통 숫자로 계산 (수치 미분)
        return math.log(x * x + 1) * math.tanh(x)

    for x0 in (-1.5, 0.3, 2.0):
        x = Value(x0)
        f(x).backward()
        print(f"x = {x0:>4}: 자동 미분 {x.grad:+.6f} · 수치 미분 {derivative(f_num, x0):+.6f}")


def train(opt_name, steps=200, verbose=True):
    net = MLP([2, 8, 1])
    params = net.parameters()
    opt = Adam(params, lr=0.05) if opt_name == "adam" else SGD(params, lr=0.2, momentum=0.0)
    losses = []
    for step in range(steps):
        loss = mse([net(x) for x in XOR_X], XOR_Y)
        loss.backward()
        opt.step()
        losses.append(loss.data)
        if verbose and step % 50 == 0:
            print(f"  {opt_name:<4} {step:>3}번째: 손실 {loss.data:.4f}")
    return net, losses


def cmd_xor():
    print("파라미터:", len(MLP([2, 8, 1]).parameters()), "개")
    for name in ("sgd", "adam"):
        net, losses = train(name)
        preds = [round(net(x).data, 2) for x in XOR_X]
        print(f"  {name:<4} 최종 손실 {losses[-1]:.5f} · 예측 {preds} (정답 {XOR_Y})")


def cmd_graph():
    a, b = Value(2.0, label="a"), Value(-3.0, label="b")
    c = a * b
    d = c + 7
    out = d.tanh()
    out.backward()
    for v, name in ((a, "a"), (b, "b"), (c, "c = a × b"), (d, "d = c + 7"), (out, "out = tanh(d)")):
        print(f"{name:<14} 값 {v.data:+.4f} · 기울기 {v.grad:+.4f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": cmd_check, "xor": cmd_xor, "graph": cmd_graph}.get(cmd, lambda: print(__doc__))()
