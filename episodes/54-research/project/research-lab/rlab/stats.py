"""통계 도구: bootstrap 신뢰 구간 · 짝지은 순열 검정 · 여러 번 검정 보정."""
import math
import torch


def mean_ci(values, level=0.95, n_boot=10000, seed=0):
    """값 목록의 평균과 bootstrap 신뢰 구간."""
    v = torch.tensor(values, dtype=torch.float); g = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(v), (n_boot, len(v)), generator=g); means = v[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([(1 - level) / 2, 1 - (1 - level) / 2]))
    return float(v.mean()), float(lo), float(hi)


def paired_permutation(a, b, n_perm=10000, seed=0):
    """같은 seed끼리 짝지은 두 방법의 차이가 우연인지: 차이의 부호를 무작위로 뒤집어 본 p값."""
    d = torch.tensor(a, dtype=torch.float) - torch.tensor(b, dtype=torch.float); g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n_perm, len(d)), generator=g) * 2 - 1
    null = (signs * d).mean(1).abs(); return float((null >= d.mean().abs() - 1e-12).float().mean())


def bonferroni(pvals, alpha=0.05):
    """검정 m번이면 기준을 α/m으로."""
    m = len(pvals); return [p < alpha / m for p in pvals]


def binom_ci(k, n, level=0.95):
    """정답률 k/n의 윌슨 신뢰 구간 (시험 데이터가 작을 때의 불확실성)."""
    z = 1.959963984540054 if level == 0.95 else 2.5758293035489; p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def multiple_tests_sim(m=20, n=200, acc=0.75, reps=1000, alpha=0.05, seed=0):
    """차이가 전혀 없는 두 방법을 m번 비교할 때, 적어도 한 번 「유의」가 나오는 비율 (보정 전 · 후).
    점수는 정답 여부(0/1)를 같은 확률로 뽑은 모의 실험, 검정은 두 비율의 z 검정."""
    g = torch.Generator().manual_seed(seed); hit_raw = hit_bonf = 0; first_p = []
    for r in range(reps):
        a = (torch.rand(m, n, generator=g) < acc).float().mean(1); b = (torch.rand(m, n, generator=g) < acc).float().mean(1)
        pbar = (a + b) / 2; z = (a - b) / torch.sqrt(2 * pbar * (1 - pbar) / n).clamp(min=1e-8)
        p = torch.erfc(z.abs() / math.sqrt(2)); first_p.append(p.tolist())
        hit_raw += bool((p < alpha).any()); hit_bonf += bool((p < alpha / m).any())
    return hit_raw / reps, hit_bonf / reps, first_p[0]
