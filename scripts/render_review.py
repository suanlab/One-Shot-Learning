"""노트북을 실행해 검토용 HTML 한 장으로 만듭니다. 그림 셀의 코드는 감추고 결과만 보여 줍니다.

사용법:
    uv run scripts/render_review.py episodes/01-computer-intro/notebook.ipynb
    uv run scripts/render_review.py examples/suanviz_demo.ipynb -o review/demo.html

결과 HTML은 브라우저로 바로 열 수 있고, 움직이는 그림도 그대로 재생됩니다.
슬라이더 같은 위젯과 GPU가 필요한 셀은 Colab에서만 동작합니다.
"""
import argparse
import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from traitlets.config import Config
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from inline_images import inline_images  # noqa: E402
from katexify import katexify  # noqa: E402
from plotly_embed import convert_outputs, inject as inject_plotly  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

BANNER = """<div style="position:sticky;top:0;z-index:50;background:#003096;color:#fff;padding:10px 18px;
font:600 14px/1.5 'Noto Sans KR','Apple SD Gothic Neo','Malgun Gothic',sans-serif;border-bottom:4px solid #FCC000">
{title} · 검토본 <span style="color:#FCC000">(실행 결과 포함)</span>
<span style="font-weight:500;color:#dbe4fb;margin-left:10px">그림을 그리는 코드는 감춰 두었습니다. 위젯과 GPU 셀은 Colab에서만 동작합니다.</span>
<a href="{colab}" style="color:#FCC000;margin-left:10px">Colab에서 열기</a></div>"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("notebook")
    p.add_argument("-o", "--output", help="결과 HTML 경로 (기본: review/<폴더 이름>.html)")
    p.add_argument("--timeout", type=int, default=900, help="셀 하나의 최대 실행 시간(초)")
    a = p.parse_args()

    path = Path(a.notebook).resolve()
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=a.timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    for cell in nb.cells:                      # \r로 덮어쓴 진행률은 마지막 모습만 남깁니다 (git push 등)
        for o in cell.get("outputs", []):
            if o.get("output_type") == "stream" and "\r" in o.text:
                o.text = "\n".join(next((q for q in reversed(line.split("\r")) if q), "")
                                   for line in re.sub(r"\x1b\[K", "", o.text).split("\n"))

    c = Config()
    c.TagRemovePreprocessor.enabled = True
    c.TagRemovePreprocessor.remove_input_tags = {"hide-input"}
    import importlib.util                      # 마크다운의 $수식$은 suanviz와 같은 LaTeX 모양 SVG로 (CDN 없이)
    spec = importlib.util.spec_from_file_location("suanviz", ROOT / "suanviz.py")
    svm = importlib.util.module_from_spec(spec); spec.loader.exec_module(svm)
    maths = []

    def keep(m):
        maths.append(svm._tex(m.group(1)))
        return f"SVTEXMARK{len(maths) - 1:04d}X"
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            cell.source = svm.TEX_RE.sub(keep, cell.source)
    convert_outputs(nb)                     # Plotly 그림 → HTML (엔진은 아래에서 한 번만 넣음)
    body, _ = HTMLExporter(config=c).from_notebook_node(nb)
    body = re.sub(r"SVTEXMARK(\d{4})X", lambda m: maths[int(m.group(1))], body)

    head = next((cell.source.splitlines()[0][2:].strip() for cell in nb.cells
                 if cell.cell_type == "markdown" and cell.source.startswith("# ")), path.stem)
    rel = path.relative_to(ROOT).as_posix()
    colab = f"https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/{rel}"
    body = re.sub(r"<link[^>]+(maxcdn|font-awesome)[^>]+>", "", body)
    body = re.sub(r"<title>.*?</title>", f"<title>{head} 검토본</title>", body, count=1, flags=re.S)
    body = re.sub(r"(<body[^>]*>)", lambda m: m.group(1) + BANNER.format(title=head, colab=colab), body, count=1)

    out = Path(a.output) if a.output else ROOT / "review" / f"{path.parent.name}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    body = re.sub(r'<script[^>]*mathjax[^>]*>\s*</script>', "", body, flags=re.I)   # 수식은 KaTeX로 미리 그림 (CDN 없음)
    out.write_text(inject_plotly(katexify(inline_images(body))), encoding="utf-8")
    print(f"만들었습니다: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
