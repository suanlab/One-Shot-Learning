"""카페 매출 리포트 (cafe-report)

    uv run main.py clean       정제 기록: 무엇을 몇 개 고쳤나
    uv run main.py stats       가게별 · 메뉴 · 월별 · 요일 · 회원 분석 표
    uv run main.py report      out/report.md 와 out/charts.png 만들기
"""
import sys
from pathlib import Path

import pandas as pd

from cafe import analyze as A, clean, load, report

pd.set_option("display.width", 120)
HERE = Path(__file__).resolve().parent


def prepared():
    orders, log = clean.clean_orders(load.read_orders())
    return clean.enrich(orders, load.read_stores(), load.read_menu()), log


def cmd_clean():
    _, log = prepared()
    for k, v in log.items():
        print(f"{k:<10} {v:>6,}")


def cmd_stats():
    df, _ = prepared()
    print("[가게별]\n", A.by_store(df), "\n")
    print("[많이 팔린 메뉴]\n", A.top_menu(df), "\n")
    print("[월별 매출]\n", A.monthly(df).map("{:,}".format), "\n")
    print("[요일 평균 매출]\n", A.weekday_avg(df), "\n")
    print("[회원 · 비회원]\n", A.member_vs_guest(df))


def cmd_report():
    df, _ = prepared()
    path = report.build(df, HERE / "out")
    print(f"리포트: {path.relative_to(HERE)}")
    print(path.read_text(encoding="utf-8").split("## 가게별")[0].strip())


if __name__ == "__main__":
    cmd = (sys.argv[1:] or ["stats"])[0]
    {"clean": cmd_clean, "stats": cmd_stats, "report": cmd_report}.get(cmd, lambda: print(__doc__))()
