"""확률 분포"""
import math


def binom_pmf(k, n, p):
    """이항 분포: n번 던져 k번 성공할 확률"""
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def normal_pdf(x, mu=0.0, sigma=1.0):
    return math.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / (sigma * math.sqrt(2 * math.pi))


def normal_cdf(x, mu=0.0, sigma=1.0):
    """정규 분포에서 x 이하일 확률 (오차 함수 erf로)"""
    return 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))


def normal_ppf(p, mu=0.0, sigma=1.0):
    """누적 확률이 p가 되는 x (이분 탐색)"""
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return mu + sigma * (lo + hi) / 2


def entropy(ps):
    """엔트로피 (비트): 평균적으로 얼마나 놀라운가"""
    return 0.0 - sum(p * math.log2(p) for p in ps if p > 0)


def cross_entropy(p, q):
    """교차 엔트로피: 진짜 분포 p를 예측 q로 설명할 때의 비용 (비트)"""
    return -sum(pi * math.log2(qi) for pi, qi in zip(p, q) if pi > 0)


def kl(p, q):
    """KL 발산 = 교차 엔트로피 − 엔트로피 (0 이상)"""
    return cross_entropy(p, q) - entropy(p)


def softmax(zs, temperature=1.0):
    m = max(zs)
    es = [math.exp((z - m) / temperature) for z in zs]
    s = sum(es)
    return [e / s for e in es]
