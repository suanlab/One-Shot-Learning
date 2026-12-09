"""노트북의 Plotly 그림(application/vnd.plotly.v1+json 출력)을 덱 · 검토본 HTML에 넣습니다.

노트북에서는 그냥 fig.show()를 씁니다 (Colab · Jupyter가 알아서 그림). 덱과 검토본을 만들 때
그 출력의 데이터로 그림 자리(div)를 만들고, Plotly 그림 엔진(plotly.min.js)을 HTML 안에 한 번만 넣습니다.
외부 CDN을 쓰지 않으므로 인터넷이 없어도, 외부 스크립트를 막는 곳(claude.ai 아티팩트)에서도 그려집니다.
"""
import json
import uuid
from pathlib import Path

MIME = "application/vnd.plotly.v1+json"


def figure_div(spec: dict) -> str:
    """Plotly 출력 하나 → <div> + 그리는 스크립트. 엔진이 늦게 읽혀도 기다렸다가 그립니다."""
    uid = "plt-" + uuid.uuid4().hex[:10]
    layout = dict(spec.get("layout", {}))
    h = int(layout.get("height") or 460)
    layout.setdefault("autosize", True)
    payload = json.dumps({"data": spec.get("data", []), "layout": layout,
                          "config": {"displaylogo": False, "responsive": True, **spec.get("config", {})}},
                         ensure_ascii=False).replace("</", "<\\/")
    return (f'<div class="plotly-fig" id="{uid}" style="width:100%;height:{h}px"></div>'
            f'<script>(function(){{var s={payload};function go(){{var d=document.getElementById("{uid}");'
            f'if(!d||!window.Plotly)return setTimeout(go,60);if(d._plotted)return;d._plotted=1;'
            f'Plotly.newPlot(d,s.data,s.layout,s.config)}}go()}})();</script>')


def plotly_js() -> str:
    import plotly
    return (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8").replace("\ufffd", "\\uFFFD")  # 정규식 안의 글자 그대로 U+FFFD를 이스케이프로


def inject(html: str) -> str:
    """Plotly 그림이 있으면 엔진을 <head>에 한 번 넣습니다."""
    if 'class="plotly-fig"' not in html:
        return html
    tag = "<script>" + plotly_js().replace("</script", "<\\/script") + "</script>"
    return html.replace("</head>", tag + "</head>", 1) if "</head>" in html else tag + html


def convert_outputs(nb) -> int:
    """노트북 출력의 Plotly JSON을 text/html로 바꿉니다 (nbconvert가 그릴 수 있게). 바꾼 개수를 돌려줍니다."""
    n = 0
    for cell in nb.cells:
        for o in cell.get("outputs", []):
            d = o.get("data", {})
            if MIME in d and "text/html" not in d:
                spec = d[MIME]
                d["text/html"] = figure_div(spec if isinstance(spec, dict) else json.loads(spec))
                n += 1
    return n
