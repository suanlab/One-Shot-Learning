"""viz-lab 검사: 그래프가 의도한 내용을 담고 있는지 (막대 순서 · 강조색 · 축 · 대화형 그래프의 구성)"""
import matplotlib.colors as mc
import numpy as np
import pandas as pd

from vizkit import charts, honest, interactive as it, style


def test_palette_is_distinct_in_lightness():
    lum = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in (mc.to_rgb(c) for c in style.PALETTE)]
    assert min(np.diff(sorted(lum))) > 0.03          # 밝기가 서로 달라 흑백 · 색약에도 구별


def test_highlight_colors():
    assert style.highlight_colors(["a", "b", "c"], "b") == [style.GRAY, style.PALETTE[0], style.GRAY]


def test_ranked_bar_sorted_and_labeled():
    fig, ax = charts.ranked_bar(pd.Series({"x": 3, "y": 10, "z": 5}), "t")
    widths = [p.get_width() for p in ax.patches]
    assert widths == sorted(widths)                    # 아래에서 위로 커짐 → 큰 것이 맨 위
    assert len(ax.texts) == 3 and not ax.xaxis.get_visible()


def test_labeled_lines_has_end_labels():
    df = pd.DataFrame({"A": [1, 2, 3], "B": [3, 2, 1]}, index=[2000, 2001, 2002])
    fig, ax = charts.labeled_lines(df, focus="A")
    assert [t.get_text() for t in ax.texts] == ["A", "B"] and ax.get_legend() is None


def test_truncated_axis_shows_both_ranges():
    fig, axes = honest.truncated_axis()
    assert axes[0].get_ylim()[0] == 95 and axes[1].get_ylim()[0] == 0


def test_area_scaling_radius():
    fig, axes = honest.area_scaling(1, 2)
    r_diam = [p.radius for p in axes[0].patches]
    r_area = [p.radius for p in axes[1].patches]
    assert abs(r_diam[1] / r_diam[0] - 2) < 1e-9 and abs((r_area[1] / r_area[0]) ** 2 - 2) < 1e-9


def test_gapminder_and_bubble():
    g = it.gapminder()
    assert g["year"].nunique() == 12 and set(g["continent"]) == set(it.CONTINENT_KO.values())
    fig = it.bubble(g)
    assert len(fig.frames) == 12 and fig.layout.xaxis.type == "log"


def test_report_is_self_contained(tmp_path):
    g = it.gapminder()
    p = it.report([it.continent_box(g), it.life_lines(g)], tmp_path / "r.html")
    text = p.read_text(encoding="utf-8")
    assert '<script src="http' not in text                       # 외부에서 불러오는 스크립트 없음
    assert text.count('class="plotly-graph-div"') == 2
