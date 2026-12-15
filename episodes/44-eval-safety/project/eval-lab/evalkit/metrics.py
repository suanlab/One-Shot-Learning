"""채점 · 통계: 정확히 일치 · 정규화 일치 · 포함 · bootstrap 신뢰 구간 · 보정 오차(ECE)."""
import re

import numpy as np


def exact(out, gold):
    return out == gold


def normalize(s):
    s = re.sub(r"^\S+의 \S+[은는] ", "", s.strip())                     # 「가결의 직업은 교사입니다」 → 「교사입니다」
    s = re.sub(r"(년)?(입니다|이다|다)$", "", s)
    return s.strip()


def norm_match(out, gold):
    return normalize(out) == normalize(gold)


def contains(out, gold):
    return gold in out


def bootstrap(oks, n=1000, seed=0):
    """정답 여부 목록 → (평균, 2.5% · 97.5% 구간)"""
    oks = np.asarray(oks, float)
    rng = np.random.default_rng(seed)
    m = [rng.choice(oks, len(oks)).mean() for _ in range(n)]
    return float(oks.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_bootstrap(a, b, n=1000, seed=0):
    """같은 문제에 대한 두 모델의 정답 여부 → (차이, 구간, A가 B보다 나은 비율)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); d.append(a[i].mean() - b[i].mean())
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(np.array(d) > 0))


def ece(conf, oks, bins=10):
    """보정 오차: 확신도 구간마다 |평균 확신도 − 정답률|의 가중 평균 → (ECE, 구간별 [(확신도, 정답률, 개수)])"""
    conf, oks = np.asarray(conf), np.asarray(oks, float)
    edges = np.linspace(0, 1, bins + 1); rows, e = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            rows.append((float(conf[m].mean()), float(oks[m].mean()), int(m.sum())))
            e += m.mean() * abs(conf[m].mean() - oks[m].mean())
    return float(e), rows
