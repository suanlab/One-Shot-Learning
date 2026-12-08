"""자동 미분의 심장: Value

값(data)과 기울기(grad)를 함께 들고 다니며, 어떤 연산으로 만들어졌는지(부모와 국소 미분)를 기억합니다.
backward()는 계산 그래프를 거꾸로 따라가며 연쇄 법칙(바깥 미분 × 안쪽 미분)으로 기울기를 쌓습니다.
"""
import math


class Value:
    def __init__(self, data, parents=(), op="", label=""):
        self.data = float(data)
        self.grad = 0.0                 # 최종 출력을 이 값으로 미분한 것 (∂out/∂self)
        self._parents = parents         # ((부모 Value, 국소 미분), ...)
        self.op = op
        self.label = label

    def __repr__(self):
        return f"Value({self.data:.4g}, grad={self.grad:.4g})"

    # ---------------------------------------------------------- 연산마다 국소 미분을 기억
    @staticmethod
    def _v(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        o = self._v(other)
        return Value(self.data + o.data, ((self, 1.0), (o, 1.0)), "+")          # d(a+b)/da = 1

    def __mul__(self, other):
        o = self._v(other)
        return Value(self.data * o.data, ((self, o.data), (o, self.data)), "×")  # d(ab)/da = b

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "지수는 숫자만"
        return Value(self.data ** k, ((self, k * self.data ** (k - 1)),), f"^{k}")  # d(a^k)/da = k a^(k-1)

    def exp(self):
        e = math.exp(self.data)
        return Value(e, ((self, e),), "exp")                                    # (e^a)' = e^a

    def log(self):
        return Value(math.log(self.data), ((self, 1 / self.data),), "log")      # (ln a)' = 1/a

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, ((self, 1 - t * t),), "tanh")                           # tanh' = 1 - tanh²

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        return Value(s, ((self, s * (1 - s)),), "σ")                            # σ' = σ(1 - σ)

    def relu(self):
        return Value(max(0.0, self.data), ((self, 1.0 if self.data > 0 else 0.0),), "relu")

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self._v(other))

    def __truediv__(self, other):
        return self * self._v(other) ** -1

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return self._v(other) - self

    def __rtruediv__(self, other):
        return self._v(other) / self

    # ---------------------------------------------------------- 거꾸로 전파
    def topo(self):
        """출력에서 거꾸로 갈 순서: 나를 만든 값들이 모두 먼저 나오도록 정렬"""
        order, seen = [], set()

        def visit(v):
            if id(v) in seen:
                return
            seen.add(id(v))
            for p, _ in v._parents:
                visit(p)
            order.append(v)
        visit(self)
        return order

    def backward(self):
        order = self.topo()
        for v in order:
            v.grad = 0.0
        self.grad = 1.0                                  # d(out)/d(out) = 1
        for v in reversed(order):
            for p, local in v._parents:
                p.grad += local * v.grad                 # 연쇄 법칙: 위에서 온 기울기 × 국소 미분 (여러 길이면 더함)
