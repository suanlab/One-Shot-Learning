import math
import random
import statistics as st

import pytest

from abstat import data, describe as d, dist, infer

rng = random.Random(0)
XS = [rng.gauss(50, 10) for _ in range(500)]
YS = [2 * x + rng.gauss(0, 5) for x in XS]


def test_describe_matches_statistics():
    assert d.mean(XS) == pytest.approx(st.mean(XS))
    assert d.median(XS) == pytest.approx(st.median(XS))
    assert d.var(XS) == pytest.approx(st.variance(XS))
    assert d.std(XS, sample=False) == pytest.approx(st.pstdev(XS))
    assert d.quantile([1, 2, 3, 4], 0.5) == 2.5


def test_corr_and_regression():
    assert d.corr(XS, YS) == pytest.approx(st.correlation(XS, YS))
    a, b = d.linregress(XS, YS)
    ref = st.linear_regression(XS, YS)
    assert (a, b) == pytest.approx((ref.slope, ref.intercept))
    assert d.corr([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)


def test_distributions():
    assert sum(dist.binom_pmf(k, 10, 0.3) for k in range(11)) == pytest.approx(1)
    nd = st.NormalDist(5, 2)
    assert dist.normal_cdf(6.5, 5, 2) == pytest.approx(nd.cdf(6.5))
    assert dist.normal_pdf(6.5, 5, 2) == pytest.approx(nd.pdf(6.5))
    assert dist.normal_ppf(0.975) == pytest.approx(1.959964, abs=1e-5)


def test_information():
    assert dist.entropy([0.5, 0.5]) == pytest.approx(1)
    assert dist.entropy([1.0]) == 0
    p, q = [0.7, 0.2, 0.1], [0.5, 0.3, 0.2]
    assert dist.kl(p, q) > 0 and dist.kl(p, p) == pytest.approx(0)
    assert dist.cross_entropy(p, q) == pytest.approx(dist.entropy(p) + dist.kl(p, q))
    s = dist.softmax([2.0, 1.0, 0.1])
    assert sum(s) == pytest.approx(1) and s[0] > s[1] > s[2]
    assert dist.softmax([2.0, 1.0], temperature=0.1)[0] > 0.99


def test_bayes_rare_disease():
    assert infer.bayes(0.01, 0.99, 0.95) == pytest.approx(0.1667, abs=1e-3)


def test_confidence_intervals_cover():
    lo, hi = infer.mean_ci(XS)
    assert lo < 50 < hi
    blo, bhi = infer.bootstrap_ci(XS, n=500)
    assert blo < d.mean(XS) < bhi
    assert abs((bhi - blo) - (hi - lo)) < 0.5


def test_ab_test_detects_difference():
    path = data.make_ab(path=None)
    assert path.exists()
    ab = data.load_ab()
    A, B = ab["A"]["clicked"], ab["B"]["clicked"]
    diff, z, p = infer.two_proportion_z(sum(A), len(A), sum(B), len(B))
    assert diff > 0
    obs, p_perm = infer.permutation_test(A, B, n=500)
    assert obs == pytest.approx(diff)
    assert abs(p - p_perm) < 0.05
    assert infer.beta_prob_b_better(sum(A), len(A), sum(B), len(B), draws=4000) > 0.9


def test_no_difference_gives_large_p():
    r = random.Random(1)
    a = [int(r.random() < 0.1) for _ in range(2000)]
    b = [int(r.random() < 0.1) for _ in range(2000)]
    _, _, p = infer.two_proportion_z(sum(a), len(a), sum(b), len(b))
    assert p > 0.05
