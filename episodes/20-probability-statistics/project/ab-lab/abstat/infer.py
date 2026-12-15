"""표본으로 모집단 추측하기: 신뢰구간, 검정, Bayes"""
import math
import random

from .describe import mean, std
from .dist import normal_cdf, normal_ppf


def mean_ci(xs, level=0.95):
    """평균의 신뢰구간 (정규 근사): 평균 ± z × 표준오차"""
    m, se = mean(xs), std(xs) / math.sqrt(len(xs))
    z = normal_ppf(0.5 + level / 2)
    return m - z * se, m + z * se


def bootstrap_ci(xs, stat=mean, level=0.95, n=2000, seed=2027):
    """bootstrap: 표본에서 다시 뽑기를 반복해 통계량이 흔들리는 폭을 봄"""
    rng = random.Random(seed)
    vals = sorted(stat([rng.choice(xs) for _ in xs]) for _ in range(n))
    lo = vals[int((1 - level) / 2 * n)]
    hi = vals[int((1 + level) / 2 * n) - 1]
    return lo, hi


def two_proportion_z(conv_a, n_a, conv_b, n_b):
    """두 전환율 차이의 z 검정. (차이, z, 양쪽 p값)"""
    pa, pb = conv_a / n_a, conv_b / n_b
    p = (conv_a + conv_b) / (n_a + n_b)
    se = math.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se
    return pb - pa, z, 2 * (1 - normal_cdf(abs(z)))


def permutation_test(a, b, n=5000, seed=2027):
    """순열 검정: 「A/B 이름표가 아무 의미 없다면」 이 정도 차이가 얼마나 자주 나올까"""
    rng = random.Random(seed)
    observed = mean(b) - mean(a)
    pool = list(a) + list(b)
    count = 0
    for _ in range(n):
        rng.shuffle(pool)
        diff = mean(pool[len(a):]) - mean(pool[:len(a)])
        if abs(diff) >= abs(observed):
            count += 1
    return observed, (count + 1) / (n + 1)


def bayes(prior, sensitivity, specificity):
    """양성이 나왔을 때 진짜일 확률 P(병 | 양성)"""
    tp = prior * sensitivity
    fp = (1 - prior) * (1 - specificity)
    return tp / (tp + fp)


def beta_prob_b_better(conv_a, n_a, conv_b, n_b, draws=20000, seed=2027):
    """Bayes A/B: 전환율을 베타 분포로 두고 B가 A보다 좋을 확률을 표본으로 어림"""
    rng = random.Random(seed)
    win = 0
    for _ in range(draws):
        a = rng.betavariate(1 + conv_a, 1 + n_a - conv_a)
        b = rng.betavariate(1 + conv_b, 1 + n_b - conv_b)
        win += b > a
    return win / draws
