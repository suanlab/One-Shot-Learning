"""Value로 만든 작은 신경망"""
import random

from .engine import Value


class Neuron:
    def __init__(self, n_in, act="tanh", rng=random):
        self.w = [Value(rng.uniform(-1, 1), label="w") for _ in range(n_in)]
        self.b = Value(0.0, label="b")
        self.act = act

    def __call__(self, x):
        z = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)   # w · x + b
        return {"tanh": z.tanh, "relu": z.relu, "linear": lambda: z}[self.act]()

    def parameters(self):
        return self.w + [self.b]


class MLP:
    """층을 쌓은 신경망. sizes = [입력 수, 은닉 수, ..., 출력 수]"""

    def __init__(self, sizes, seed=2027):
        rng = random.Random(seed)
        self.layers = [[Neuron(a, "tanh" if i < len(sizes) - 2 else "linear", rng) for _ in range(b)]
                       for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]

    def __call__(self, x):
        for layer in self.layers:
            x = [n(x) for n in layer]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for n in layer for p in n.parameters()]


def mse(preds, ys):
    return sum((p - y) ** 2 for p, y in zip(preds, ys)) / len(ys)
