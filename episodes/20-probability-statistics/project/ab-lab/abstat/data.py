"""실습 데이터 읽기 · 만들기"""
import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def make_ab(path=None, n=10000, p_a=0.100, p_b=0.118, seed=2027):
    """가짜 A/B 테스트 기록: 방문자마다 그룹(A/B), 클릭(0/1), 머문 시간(초)"""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        g = "A" if i % 2 == 0 else "B"
        clicked = int(rng.random() < (p_a if g == "A" else p_b))
        seconds = round(rng.lognormvariate(3.4 + 0.25 * clicked + (0.03 if g == "B" else 0), 0.6), 1)
        rows.append((i + 1, g, clicked, seconds))
    path = Path(path or HERE / "data" / "ab_test.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["visitor", "group", "clicked", "seconds"])
        w.writerows(rows)
    return path


def load_ab(path=None):
    path = Path(path or HERE / "data" / "ab_test.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {"A": {"clicked": [], "seconds": []}, "B": {"clicked": [], "seconds": []}}
    for r in rows:
        out[r["group"]]["clicked"].append(int(r["clicked"]))
        out[r["group"]]["seconds"].append(float(r["seconds"]))
    return out
