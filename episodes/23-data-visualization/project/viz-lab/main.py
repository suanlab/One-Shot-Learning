"""세계 데이터 리포트 (viz-lab)

    uv run main.py gallery     스타일을 입힌 그래프와 거짓말 · 고친 그래프 PNG를 out/ 에
    uv run main.py report      대화형 리포트 out/report.html (인터넷 없이 열림)
    uv run main.py facts       리포트의 숫자 요약
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

from vizkit import charts, honest, interactive as it, style

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def facts(g):
    y0, y1 = g[g.year == 1952], g[g.year == 2007]
    w = lambda d: (d["lifeExp"] * d["pop"]).sum() / d["pop"].sum()  # noqa: E731  인구로 가중한 평균
    kr = g[g.country == "Korea, Rep."].set_index("year")["lifeExp"]
    return {
        "나라 수": g["country"].nunique(),
        "세계 기대 수명 1952 → 2007": f"{w(y0):.1f}세 → {w(y1):.1f}세",
        "대한민국 기대 수명 1952 → 2007": f"{kr.loc[1952]:.1f}세 → {kr.loc[2007]:.1f}세",
        "2007년 가장 긴 나라": y1.loc[y1["lifeExp"].idxmax(), "country"],
        "2007년 대륙별 중앙값 (세)": y1.groupby("continent")["lifeExp"].median().round(1).to_dict(),
    }


def cmd_facts():
    for k, v in facts(it.gapminder()).items():
        print(f"{k}: {v}")


def cmd_gallery():
    matplotlib.use("Agg")
    style.use()
    OUT.mkdir(exist_ok=True)
    g = it.gapminder()
    y07 = g[g.year == 2007]
    fig, _ = charts.ranked_bar(y07.groupby("continent")["lifeExp"].median().round(1), "2007년 대륙별 기대 수명 중앙값", focus="아시아", unit="세")
    fig.savefig(OUT / "ranked_bar.png"); n = 1
    ko = {"Korea, Rep.": "대한민국", "Japan": "일본", "China": "중국", "India": "인도"}
    wide = g[g.country.isin(ko)].assign(country=lambda d: d.country.map(ko)).pivot(index="year", columns="country", values="lifeExp")
    fig, _ = charts.labeled_lines(wide, "기대 수명 (세)", focus="대한민국"); fig.savefig(OUT / "lines.png"); n += 1
    for name, f in [("truncated", honest.truncated_axis()), ("area", honest.area_scaling())]:
        f[0].savefig(OUT / f"honest_{name}.png"); n += 1
    print(f"그래프 {n}개를 {OUT.relative_to(HERE)}/ 에 저장했습니다")


def cmd_report():
    g = it.gapminder()
    notes = [f"{k}: {v}" for k, v in facts(g).items()] + ["자료: Gapminder (plotly.express.data), 1952 ~ 2007년 5년 간격"]
    path = it.report([it.bubble(g), it.life_lines(g), it.continent_box(g)], OUT / "report.html", notes=notes)
    print(f"리포트: {path.relative_to(HERE)} ({path.stat().st_size / 1e6:.1f} MB, 브라우저로 열기)")


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    cmd = (sys.argv[1:] or ["facts"])[0]
    {"facts": cmd_facts, "gallery": cmd_gallery, "report": cmd_report}.get(cmd, lambda: print(__doc__))()
