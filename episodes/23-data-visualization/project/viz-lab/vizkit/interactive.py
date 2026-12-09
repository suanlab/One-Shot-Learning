"""Plotly 대화형 그래프와 여러 그래프를 묶은 HTML 리포트"""
import html
from pathlib import Path

import plotly.express as px
import plotly.io as pio

TEMPLATE = dict(layout=dict(font=dict(family="Noto Sans KR, sans-serif", color="#1A1F36"),
                            colorway=["#003096", "#427EF0", "#A842EA", "#6D319E", "#FCC000", "#7F8796"],
                            plot_bgcolor="white", paper_bgcolor="white",
                            xaxis=dict(gridcolor="#E3E9F6", zeroline=False), yaxis=dict(gridcolor="#E3E9F6", zeroline=False),
                            title=dict(x=0.02, font=dict(size=18))))
pio.templates["suanlab"] = TEMPLATE
CONTINENT_KO = {"Asia": "아시아", "Europe": "유럽", "Africa": "아프리카", "Americas": "아메리카", "Oceania": "오세아니아"}


def gapminder():
    """세계 142개 나라의 1952 ~ 2007년 기대 수명 · 1인당 소득 · 인구 (Gapminder, plotly에 들어 있는 자료)."""
    g = px.data.gapminder()
    return g.assign(continent=g["continent"].map(CONTINENT_KO))


def bubble(g, animate=True):
    """1인당 소득(로그) × 기대 수명, 원의 넓이 = 인구, 색 = 대륙. animate=True면 연도마다 재생."""
    kw = dict(animation_frame="year", animation_group="country") if animate else {}
    fig = px.scatter(g, x="gdpPercap", y="lifeExp", size="pop", color="continent", hover_name="country",
                     log_x=True, size_max=55, range_x=[200, 60000], range_y=[25, 90], template="suanlab",
                     labels={"gdpPercap": "1인당 소득 (달러, 로그)", "lifeExp": "기대 수명 (세)", "continent": "대륙",
                             "pop": "인구", "year": "연도"},
                     title="소득이 오르면 수명도 늘어날까 (1952 ~ 2007)", **kw)
    fig.update_layout(height=520)
    return fig


def life_lines(g, countries=("대한민국",)):
    ko = {"Korea, Rep.": "대한민국", "Japan": "일본", "China": "중국", "India": "인도", "United States": "미국"}
    d = g[g["country"].isin(ko)].assign(country=lambda t: t["country"].map(ko))
    fig = px.line(d, x="year", y="lifeExp", color="country", markers=True, template="suanlab",
                  labels={"year": "연도", "lifeExp": "기대 수명 (세)", "country": "나라"}, title="다섯 나라의 기대 수명")
    for tr in fig.data:
        if tr.name not in countries:
            tr.line.color = "#C9CED8"; tr.marker.color = "#C9CED8"
    fig.update_layout(height=420)
    return fig


def continent_box(g, year=2007):
    d = g[g["year"] == year]
    fig = px.box(d, x="continent", y="lifeExp", points="all", hover_name="country", color="continent", template="suanlab",
                 labels={"continent": "대륙", "lifeExp": "기대 수명 (세)"}, title=f"{year}년 대륙별 기대 수명")
    fig.update_layout(height=420, showlegend=False)
    return fig


def report(figs, path, title="세계 데이터 리포트", notes=()):
    """그래프 여러 개를 HTML 파일 하나로. 첫 그래프에만 엔진(plotly.js)을 넣어 인터넷 없이 열립니다."""
    parts = [f"<h1>{html.escape(title)}</h1>"] + [f"<p>{html.escape(n)}</p>" for n in notes]
    for i, f in enumerate(figs):
        parts.append(f.to_html(full_html=False, include_plotlyjs=(i == 0), config={"displaylogo": False}))
    page = ('<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>' + html.escape(title) + "</title>"
            "<style>body{font-family:'Noto Sans KR',sans-serif;max-width:1000px;margin:32px auto;color:#1A1F36}"
            "h1{color:#003096}</style></head><body>" + "\n".join(parts) + "</body></html>")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
