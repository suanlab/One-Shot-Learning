"""기울기를 따라 파라미터를 고치는 방법"""
import math


class SGD:
    """경사하강법: 기울기의 반대 방향으로 lr만큼"""

    def __init__(self, params, lr=0.1, momentum=0.0):
        self.params, self.lr, self.mu = list(params), lr, momentum
        self.v = [0.0] * len(self.params)

    def step(self):
        for i, p in enumerate(self.params):
            self.v[i] = self.mu * self.v[i] + p.grad      # 모멘텀: 지난 방향을 조금 이어 감
            p.data -= self.lr * self.v[i]


class Adam:
    """방향(1차 모멘트)과 크기(2차 모멘트)를 따로 평균 내서, 파라미터마다 보폭을 맞춤"""

    def __init__(self, params, lr=0.05, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, (self.b1, self.b2), self.eps = list(params), lr, betas, eps
        self.m = [0.0] * len(self.params)
        self.s = [0.0] * len(self.params)
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.s[i] = self.b2 * self.s[i] + (1 - self.b2) * g * g
            m_hat = self.m[i] / (1 - self.b1 ** self.t)
            s_hat = self.s[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * m_hat / (math.sqrt(s_hat) + self.eps)


def gradient_descent(grad_f, x0, lr=0.1, steps=50):
    """함수의 기울기(grad_f)만 알면 되는 일반 경사하강법. 지나간 점들을 돌려줍니다"""
    xs = [list(x0)]
    x = list(x0)
    for _ in range(steps):
        g = grad_f(x)
        x = [xi - lr * gi for xi, gi in zip(x, g)]
        xs.append(list(x))
    return xs
