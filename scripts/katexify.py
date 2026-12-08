"""덱 · 검토본 HTML의 수식 그림(SVG)을 KaTeX HTML 글자로 바꿉니다.

suanviz는 $...$ 수식을 matplotlib로 그린 SVG(`<svg class="sv-tex">`, 원문은 `<title>`)로 넣습니다.
이 SVG는 Colab에서도 그대로 보이지만 글자가 아니라 선택 · 복사가 안 됩니다.
슬라이드 덱과 검토본을 만들 때 원문을 KaTeX로 다시 그려 진짜 글자로 바꿉니다.

- 외부 CDN 없음: KaTeX CSS와 글꼴(woff2)을 HTML 안에 넣습니다 (약 300 KB).
- 복사하면 LaTeX 원문이 나옵니다 (KaTeX copy-tex).
- node나 KaTeX(`npm install`)가 없거나 KaTeX가 못 그리는 수식은 SVG를 그대로 둡니다.
"""
import base64
import html as _html
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "node_modules" / "katex" / "dist"
SVG = re.compile(r'<svg\b(?=[^>]*\bclass="sv-tex")[^>]*\baria-label="([^"]*)"[^>]*>.*?</svg>', re.S)   # 속성 순서가 바뀌어도 (nbconvert)
MATRIX = re.compile(r"\\left\[\\genfrac\{\}\{\}\{0\}\{0?\}\{([^{}]*)\}\{([^{}]*)\}\\;\\genfrac\{\}\{\}\{0\}\{0?\}\{([^{}]*)\}\{([^{}]*)\}\\right\]")
ERRORS: list = []   # KaTeX가 못 그려 SVG로 남은 원문


def prep(src: str) -> str:
    src = MATRIX.sub(lambda m: r"\begin{bmatrix}%s & %s \\ %s & %s\end{bmatrix}" % (m[1], m[3], m[2], m[4]), src)
    src = re.sub(r"\\lim(?!its)(?=\s*_)", r"\\lim\\limits", src)   # lim의 h→0은 아래에
    return re.sub(r"\\frac(?=\s*\{)", r"\\dfrac", src)      # 글줄 속 분수도 본문 크기로 (SVG와 같게)


def _assets() -> str:
    css = (DIST / "katex.min.css").read_text(encoding="utf-8")

    def font(m: re.Match) -> str:     # @font-face의 src를 woff2 data URI 하나로
        name = re.search(r"fonts/([\w-]+)\.woff2", m.group(0)).group(1)
        b64 = base64.b64encode((DIST / "fonts" / f"{name}.woff2").read_bytes()).decode()
        return f'src:url(data:font/woff2;base64,{b64}) format("woff2")'
    css = re.sub(r"src:url\(fonts/[^;}]*", font, css)
    js = (DIST / "contrib" / "copy-tex.min.js").read_text(encoding="utf-8")
    extra = ".sv-katex{display:inline-block;text-indent:0}.s-big .s-num .sv-katex{padding-bottom:.14em}.katex{font-size:1.08em}.katex-display{margin:0}.katex .mfrac .frac-line{border-color:currentColor}"
    return f'<style id="sv-katex">{css}{extra}</style><script>{js}</script>'


def available() -> bool:
    return shutil.which("node") is not None and (DIST / "katex.min.css").is_file()


def katexify(html: str) -> str:
    """HTML 안의 모든 수식 SVG를 KaTeX HTML로 바꿉니다. 바꿀 것이 없거나 KaTeX가 없으면 그대로 돌려줍니다."""
    found = SVG.findall(html)
    if not found or not available():
        return html
    srcs = sorted({_html.unescape(t) for t in found})
    res = subprocess.run(["node", str(Path(__file__).with_name("katex_render.cjs"))],
                         input=json.dumps([prep(s) for s in srcs]), capture_output=True, text=True,
                         cwd=ROOT, check=True, encoding="utf-8")
    table = dict(zip(srcs, json.loads(res.stdout)))
    ERRORS.extend(s for s, h in table.items() if h is None)

    def rep(m: re.Match) -> str:
        h = table.get(_html.unescape(m.group(1)))
        return f'<span class="sv-tex sv-katex">{h}</span>' if h else m.group(0)
    html = SVG.sub(rep, html)
    tag = _assets()
    return html.replace("</head>", tag + "</head>", 1) if "</head>" in html else tag + html


if __name__ == "__main__":     # python scripts/katexify.py 덱.html [...]  → 그 자리에서 바꿈
    import sys
    for p in sys.argv[1:]:
        f = Path(p)
        f.write_text(katexify(f.read_text(encoding="utf-8")), encoding="utf-8")
        print(f"수식을 KaTeX로: {f}", f"(못 그림 {len(ERRORS)}개)" if ERRORS else "")
