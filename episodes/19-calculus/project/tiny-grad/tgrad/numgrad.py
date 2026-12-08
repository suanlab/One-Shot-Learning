"""수치 미분: 아주 조금 움직여 보고 기울기를 어림합니다 (자동 미분의 답을 검사할 때)"""


def derivative(f, x, h=1e-5):
    """중앙 차분: (f(x + h) - f(x - h)) / 2h"""
    return (f(x + h) - f(x - h)) / (2 * h)


def gradient(f, xs, h=1e-5):
    """여러 입력의 함수에서 입력마다 편미분"""
    g = []
    for i in range(len(xs)):
        up, dn = list(xs), list(xs)
        up[i] += h
        dn[i] -= h
        g.append((f(up) - f(dn)) / (2 * h))
    return g
