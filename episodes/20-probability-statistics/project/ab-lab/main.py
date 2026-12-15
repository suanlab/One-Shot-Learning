"""A/B 테스트 분석기

    uv run main.py abtest      버튼 A와 B 중 어느 쪽이 클릭을 더 받나 (빈도주의 + Bayes)
    uv run main.py bayes       검사가 양성일 때 진짜 병일 확률
    uv run main.py simulate    주사위 평균으로 중심극한정리 보기
"""
import random
import sys

from abstat import data, describe as d, infer


def cmd_abtest():
    ab = data.load_ab()
    A, B = ab["A"], ab["B"]
    ca, na, cb, nb = sum(A["clicked"]), len(A["clicked"]), sum(B["clicked"]), len(B["clicked"])
    print(f"A: {ca}/{na} 클릭 ({ca / na:.2%}) · B: {cb}/{nb} 클릭 ({cb / nb:.2%})")
    diff, z, p = infer.two_proportion_z(ca, na, cb, nb)
    print(f"차이 {diff:+.2%}p · z = {z:.2f} · p값 = {p:.4f} → {'유의함 (p < 0.05)' if p < 0.05 else '우연일 수 있음'}")
    lo, hi = infer.bootstrap_ci(B["clicked"], n=1000)
    print(f"B 전환율 95% 신뢰구간 (bootstrap): {lo:.2%} ~ {hi:.2%}")
    print(f"B가 A보다 좋을 확률 (Bayes): {infer.beta_prob_b_better(ca, na, cb, nb):.1%}")
    print(f"머문 시간 중앙값: A {d.median(A['seconds']):.1f}초 · B {d.median(B['seconds']):.1f}초 (평균 A {d.mean(A['seconds']):.1f} · B {d.mean(B['seconds']):.1f})")


def cmd_bayes(prior=0.01, sens=0.99, spec=0.95):
    print(f"유병률 {prior:.0%} · 민감도 {sens:.0%} · 특이도 {spec:.0%}")
    print(f"양성일 때 진짜 병일 확률: {infer.bayes(prior, sens, spec):.1%}")
    print(f"두 번 연속 양성이면: {infer.bayes(infer.bayes(prior, sens, spec), sens, spec):.1%}")


def cmd_simulate(n_dice=30, trials=5000):
    rng = random.Random(2027)
    means = [d.mean([rng.randint(1, 6) for _ in range(n_dice)]) for _ in range(trials)]
    print(f"주사위 {n_dice}개 평균을 {trials}번: 평균 {d.mean(means):.3f} (이론 3.5) · 표준편차 {d.std(means):.3f} (이론 {1.7078 / n_dice ** 0.5:.3f})")
    lo, hi = d.quantile(means, 0.025), d.quantile(means, 0.975)
    print(f"가운데 95%: {lo:.2f} ~ {hi:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "abtest"
    {"abtest": cmd_abtest, "bayes": cmd_bayes, "simulate": cmd_simulate}.get(cmd, lambda: print(__doc__))()
