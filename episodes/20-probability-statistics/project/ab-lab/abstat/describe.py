"""데이터를 숫자 몇 개로 요약하기"""
import math


def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def var(xs, sample=True):
    """분산: 평균에서 떨어진 거리의 제곱 평균. 표본이면 n − 1로 나눔"""
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - (1 if sample else 0))


def std(xs, sample=True):
    return math.sqrt(var(xs, sample))


def quantile(xs, q):
    """q 분위수 (0 ~ 1), 선형 보간"""
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def corr(xs, ys):
    """피어슨 상관계수: 함께 커지면 +1, 반대로 움직이면 −1, 관계없으면 0"""
    mx, my = mean(xs), mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy)


def linregress(xs, ys):
    """최소 제곱 직선 y = a x + b"""
    mx, my = mean(xs), mean(ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return a, my - a * mx
