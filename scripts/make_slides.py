"""강의 노트북으로 HTML 슬라이드 덱을 만듭니다. 파일 하나로 열리고, 그림은 살아 움직입니다.

사용법:
    uv run scripts/make_slides.py episodes/01-computer-intro
    uv run scripts/make_slides.py episodes/01-computer-intro --pdf        # 인쇄용 PDF도 (Chromium)
    uv run scripts/make_slides.py episodes/01-computer-intro --no-exec    # 노트북에 저장된 출력을 그대로 씀

결과: episodes/NN-name/slides/NN-name.html  (저장소에는 올리지 않습니다)

덱 조작
- → · Space · PageDown · 클릭(오른쪽): 다음. 단계가 있는 그림은 단계를 먼저 넘기고, 마지막 단계에서 다음 슬라이드로
- ← · PageUp · 클릭(왼쪽 28%): 이전   Home · End: 처음 · 끝
- N: 발표자 노트   H: 상단 바 숨기기 (녹화용)   F: 전체 화면   #s12: 12번 슬라이드로 바로
- 인쇄(Ctrl+P)하면 한 장에 한 슬라이드씩, 그림은 마지막 단계의 모습으로 나옵니다

노트북에서 슬라이드로 옮기는 규칙
- 표지 → 목차 → 이 강의에서 만들 것 · 학습 목표
- 챕터(`## 제목` + `<!-- chapter -->`): 어두운 챕터 슬라이드, 「이 챕터의 핵심」 문장을 부제로
- `###` 소제목마다 글머리표 슬라이드 (6줄이 넘으면 나눔), 표는 표 슬라이드
- 그림 셀(코드를 감춘 셀): 그림 슬라이드에 suanviz 출력을 그대로 넣음. 단계 설명은 발표자 노트로
- 코드 셀: 코드와 실행 결과를 나란히. 확인용 assert 셀은 넣지 않음
- 문단 설명은 발표자 노트로
"""
import argparse
import functools
import html
import json
import re
from pathlib import Path

import nbformat
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from inline_images import inline_images  # noqa: E402
from katexify import katexify  # noqa: E402
from plotly_embed import MIME as PLOTLY, figure_div, inject as inject_plotly  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_BULLETS, MAX_CHARS, MAX_CODE, MAX_OUT = 6, 330, 26, 22


# ---------------------------------------------------------------- 노트북 읽기

def md_html(text: str) -> str:
    """한 줄 마크다운(**굵게**, `코드`, [링크](url), $수식$)을 HTML로 바꿉니다."""
    text = re.sub(r"<(?!/?(?:b|i|br|sub|sup)\b)[^>]+>", "", text)
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|\$(?!\s)[^$\n]+?(?<!\s)\$)", text):
        if not part:
            continue
        if _sv().TEX_RE.fullmatch(part):
            out.append(_sv()._tex(part[1:-1]))          # $수식$ → LaTeX 모양 SVG
        elif part.startswith("**"):
            out.append(f"<b>{md_html(part[2:-2])}</b>")
        elif part.startswith("`"):
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
        elif part.startswith("["):
            m = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part)
            out.append(f'<a href="{html.escape(m.group(2))}" target="_blank" rel="noopener">{html.escape(m.group(1))}</a>')
        else:
            out.append(html.escape(part))
    return "".join(out).strip()


def plain(text: str) -> str:
    text = re.sub(r"\$(?!\s)([^$\n]+?)(?<!\s)\$", r"\1", text)      # 메모 · 대본에는 수식 글자 그대로
    return re.sub(r"<[^>]+>", "", html.unescape(md_html(text))).strip()


def parse_md_block(src: str):
    """마크다운 덩어리 하나를 bullets(level, text) / tables / notes로 나눕니다."""
    bullets, tables, notes, cur_table = [], [], [], None
    for line in src.split("\n"):
        s = line.rstrip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            if cur_table is None:
                cur_table = []
                tables.append(cur_table)
            cur_table.append(cells)
            continue
        cur_table = None
        ans = re.search(r"<summary>.*?</summary>(.*?)</details>", s)
        m = re.match(r"^(\s*)(?:[-*]|\d+\.)\s+(.*)", s)
        if m and not s.lstrip().startswith("<details"):
            level = min(1, len(m.group(1)) // 2)
            item = re.sub(r"<details>.*", "", m.group(2)).strip()
            if item and not re.fullmatch(r"\[[ x]\]\s*", item):
                bullets.append((level, re.sub(r"^\[[ x]\]\s*", "", item)))
            if ans:
                notes.append("정답: " + plain(ans.group(1)))
            continue
        if ans:
            notes.append("정답: " + plain(ans.group(1)))
        elif s.startswith(">"):
            notes.append(plain(s.lstrip("> ")))
        elif s.strip() and not s.startswith("<!--") and not s.startswith("#"):
            notes.append(plain(s))
    return bullets, tables, notes


def chapter_items(nb):
    """노트북을 슬라이드 항목 목록으로 바꿉니다."""
    cells = nb.cells
    head = next(c.source.splitlines()[0][2:].strip() for c in cells
                if c.cell_type == "markdown" and c.source.startswith("# "))
    stage = ""
    for c in cells:
        if c.cell_type == "markdown" and c.source.startswith("# "):
            m = re.search(r"\*\*(.+?)\*\*", c.source)
            stage = m.group(1) if m else ""
            break
    intro, items, in_ch = {}, [], False
    for i, c in enumerate(cells):
        src = c.source
        if c.metadata.get("slide") == "skip" and c.cell_type == "markdown":
            continue                        # 슬라이드에서 뺀 실습 셀의 안내 문장
        if c.cell_type == "markdown":
            first = src.split("\n", 1)[0]
            if first.startswith("## ") and not in_ch and "<!-- chapter" not in src:
                key = first[3:].strip()
                if key in ("이 강의에서 만들 것", "학습 목표"):
                    intro[key] = parse_md_block(src.split("\n", 1)[1] if "\n" in src else "")
                continue
            if first.startswith("## "):
                in_ch = True
                title = first[3:].strip()
                core = re.search(r">\s*\*\*이 챕터의 핵심\*\*:\s*(.+)", src)
                if title.startswith("실습 프로젝트: {{"):
                    title = "실습 프로젝트"
                mark = re.search(r"<!-- chapter:\s*(\w+)", src)
                num = mark.group(1) if mark else None
                num = int(num) if num and num.isdigit() else {"V": "검증", "E": "정리"}.get(num, num)
                items.append(dict(kind="section" if "<!-- chapter" in src else "heading", title=title,
                                  sub=core.group(1).strip() if core else "", n=num))
                body = src.split("\n", 1)[1] if "\n" in src else ""
                body = re.sub(r"<!--.*?-->", "", body)
                body = re.sub(r">\s*\*\*이 챕터의 핵심\*\*:.*", "", body)
                blocks = re.split(r"^### ", body, flags=re.M)
                items.append(dict(kind="md", title=title, src=blocks[0]))
                for b in blocks[1:]:
                    t, _, rest = b.partition("\n")
                    items.append(dict(kind="md", title=t.strip(), src=rest))
            elif in_ch:
                if src.startswith("---") or src.startswith("ⓒ"):
                    continue
                blocks = re.split(r"^### ", src, flags=re.M)
                parent = next((x["title"] for x in reversed(items) if x["kind"] in ("section", "heading")), "")
                items.append(dict(kind="md", title=parent, src=blocks[0]))
                for b in blocks[1:]:
                    t, _, rest = b.partition("\n")
                    if t.strip() != "확인해 보기":
                        items.append(dict(kind="md", title=t.strip(), src=rest))
        elif in_ch and c.cell_type == "code":
            if re.search(r"\bsv\.(?:slides?|block)\(", src):   # sv.slides([...]), sv.slide(...), sv.block(...)
                items.append(dict(kind="slides", cell=i))
            elif c.metadata.get("cellView") == "form" or "hide-input" in c.metadata.get("tags", []):
                t = re.sub(r"\{.*\}", "", src.split("\n", 1)[0].replace("#@title", "")).strip()
                items.append(dict(kind="figure", title=re.sub(r"^그림:\s*", "", t) or "그림", cell=i))
            elif sum(l.strip().startswith("assert") for l in src.splitlines()) >= 1 and len(src.splitlines()) <= 14:
                continue                    # 「확인해 보기」 검증 셀은 슬라이드에 넣지 않습니다
            elif c.metadata.get("slide") == "skip":
                continue                    # 슬라이드에는 넣지 않는 실습 셀 (Colab에서만)
            elif c.metadata.get("slide") == "output":
                items.append(dict(kind="result", cell=i, src=src, title=c.metadata.get("slide_title", "")))
            elif src.strip() and not src.strip().startswith("# 실습 프로젝트 코드") and not src.strip().startswith("# AI가 만든 코드"):
                items.append(dict(kind="code", cell=i, src=src, title=c.metadata.get("slide_title", "")))
    return head, stage, intro, items


def execute(nb, path: Path):
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=900, kernel_name="python3", allow_errors=True,
                   resources={"metadata": {"path": str(path.parent)}}).execute()


def figure_html(cell) -> tuple[str, str]:
    """그림 셀의 출력을 (슬라이드에 넣을 HTML, 발표자 노트)로 돌려줍니다."""
    for o in cell.get("outputs", []):
        d = o.get("data", {})
        if PLOTLY in d:                                   # Plotly 대화형 그림
            return f'<div class="plotfig">{figure_div(d[PLOTLY])}</div>', ""
        if "text/html" in d:
            h = d["text/html"]
            h = "".join(h) if isinstance(h, list) else h
            notes = ""
            fb = re.search(r'<ol class="fb">(.*?)</ol>', h, re.S)
            if fb:
                notes = "\n".join(re.sub(r"<[^>]+>", "", html.unescape(x)).strip()
                                  for x in re.findall(r"<li>(.*?)</li>", fb.group(1), re.S))
            h = re.sub(r'<link[^>]+font-awesome[^>]*>', "", h)   # 외부 아이콘 글꼴 대신 문자로 그립니다 (CSS 참고)
            if 'class="btn ghost toggle"' in h:        # 단계 그림은 발표자가 넘깁니다
                h = h.replace('"autoplay": true', '"autoplay": false').replace('"repeat": true', '"repeat": false')
            return h, notes
        if "image/png" in d:
            return f'<img class="png" alt="" src="data:image/png;base64,{d["image/png"]}">', ""
    return "", ""


def slide_specs(cell) -> list:
    """sv.slides 셀의 출력에 들어 있는 슬라이드 정의(JSON)를 읽습니다."""
    for o in cell.get("outputs", []):
        h = o.get("data", {}).get("text/html")
        h = "".join(h) if isinstance(h, list) else h
        m = h and re.search(r'<script type="application/json" class="sv-slides-spec">(.*?)</script>', h, re.S)
        if m:
            return json.loads(m.group(1))
    return []


ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def carriage(text: str) -> str:
    """진행률처럼 \r로 같은 줄을 덮어쓴 출력은 터미널처럼 마지막 모습만 남깁니다."""
    return "\n".join(next((p for p in reversed(line.split("\r")) if p), "") for line in text.split("\n"))


def code_output(cell, limit=MAX_OUT) -> tuple[str, str]:
    """(텍스트 결과, 그림 결과 HTML)."""
    texts, img = [], ""
    for o in cell.get("outputs", []):
        d = o.get("data", {})
        if o.get("output_type") == "stream":
            texts.append(carriage(ANSI.sub("", o.get("text", ""))))   # 터미널 색 코드는 지웁니다
        elif PLOTLY in d:
            img += f'<div class="plotfig">{figure_div(d[PLOTLY])}</div>'
        elif "image/png" in d:
            img = f'<img class="png" alt="" src="data:image/png;base64,{d["image/png"]}">'
        elif "text/html" in d and 'class="dataframe"' in "".join(d["text/html"]):     # pandas 표는 표 그대로
            h = "".join(d["text/html"])
            h = re.sub(r"<style.*?</style>", "", h, flags=re.S)
            h = re.sub(r'\s(border|style)="[^"]*"', "", h)
            img += f'<div class="dfout">{h}</div>'
        elif "text/plain" in d and "text/html" not in d:
            texts.append(d["text/plain"])
        elif o.get("output_type") == "error":
            texts.append(f'{o.get("ename")}: {o.get("evalue")}')
    lines = "".join(texts).rstrip("\n").split("\n") if texts else []
    return "\n".join(lines[:limit] + (["…"] if len(lines) > limit else [])), img


# ---------------------------------------------------------------- 슬라이드 조각

def is_shell(src: str) -> bool:
    """셀이 터미널 명령(`!명령`)과 주석으로만 이루어져 있는지."""
    ls = [l.strip() for l in src.split("\n") if l.strip()]
    return bool(ls) and all(l.startswith(("!", "#", "%cd")) for l in ls) and any(l.startswith("!") for l in ls)


def shell_html(src: str) -> str:
    """`!명령`은 `$ 명령`으로, 주석은 주석색으로 보여 줍니다."""
    out = []
    for l in src.split("\n"):
        t = l.strip()
        if t.startswith("!"):
            out.append(f'<span class="gp">$</span> <span class="nb">{html.escape(t[1:].strip())}</span>')
        elif t.startswith("%cd"):
            out.append(f'<span class="gp">$</span> <span class="nb">cd {html.escape(t[3:].strip())}</span>')
        elif t.startswith("#"):
            out.append(f'<span class="c1">{html.escape(t)}</span>')
        else:
            out.append(html.escape(l))
    return "\n".join(out)


def highlight(src: str, lang: str = "python") -> str:
    try:
        from pygments import highlight as hl
        from pygments.formatters import HtmlFormatter
        from pygments.lexers import CLexer, PythonLexer
        return hl(src, CLexer() if lang == "c" else PythonLexer(), HtmlFormatter(nowrap=True))
    except ImportError:
        return html.escape(src)


C_MAGIC = re.compile(r"^%%(c\s|writefile\s+\S+\.[ch]\b)")


def c_source(src: str):
    """%%c 파일.c 또는 %%writefile 파일.c 셀이면 (C 코드, 파일 이름)을, 아니면 None을 돌려줍니다."""
    first, _, rest = src.partition("\n")
    if C_MAGIC.match(first):
        return rest, first.split()[1] if len(first.split()) > 1 else ""
    return None


@functools.lru_cache(maxsize=None)
def logo_svg(cls="lg") -> str:
    return _sv()._logo_svg(48, cls).replace('style="width:48px;height:48px" ', "")


def header(title, sub=""):
    return (f'<header class="sh"><h2 class="st">{md_html(title)}</h2>'
            + (f'<div class="ss">{md_html(sub)}</div>' if sub else "") + "</header>")


def ul(items):
    return '<ul class="pts">' + "".join(
        f'<li class="l{lvl}">{md_html(t)}</li>' for lvl, t in items) + "</ul>"


def table_html(rows):
    rows = [r for r in rows if any(x.strip() for x in r)]
    head, body = rows[0], rows[1:]
    return ('<table class="tbl"><thead><tr>' + "".join(f"<th>{md_html(c)}</th>" for c in head)
            + "</tr></thead><tbody>" + "".join(
                "<tr>" + "".join(f"<td>{md_html(c)}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table>")


def chunks(items):
    out, cur, n = [], [], 0
    for it in items:
        if cur and (len(cur) >= MAX_BULLETS or n + len(it[1]) > MAX_CHARS) and it[0] == 0:
            out.append(cur)
            cur, n = [], 0
        cur.append(it)
        n += len(it[1])
    if cur:
        out.append(cur)
    return out


def keywords(title: str, n=2):
    words = [w for w in re.split(r"[\s:·,()「」/]+", title) if 1 < len(w) <= 5 and w not in ("한번에", "끝내기")]
    return words[:n]


def short_title(t: str, limit: int = 48) -> str:
    """주석 제목이 길면 낱말 중간에서 자르지 않습니다: 「머리: 설명」은 머리만, 아니면 띄어쓰기에서 끊고 「…」."""
    t = t.strip()
    if len(t) <= limit:
        return t
    head = t.split(":", 1)[0].strip()
    if ":" in t and 2 <= len(head) <= limit:
        return head
    cut = t[:limit - 1]
    return (cut.rsplit(" ", 1)[0] if " " in cut else cut).rstrip(" ·,(") + "…"


def code_title(src: str, fallback: str) -> tuple[str, str]:
    csrc = c_source(src)
    if csrc:                                    # C 셀: 첫 줄의 「// 제목」을 제목으로
        body = csrc[0].rstrip("\n").split("\n")
        if body and body[0].startswith("//"):
            return short_title(body[0].lstrip("/ ")), src.split("\n", 1)[0] + "\n" + "\n".join(body[1:]).lstrip("\n")
        return fallback, src.rstrip("\n")
    lines = src.rstrip("\n").split("\n")
    if lines and lines[0].startswith("#"):
        return short_title(lines[0].lstrip("# ")), "\n".join(lines[1:]).lstrip("\n")
    return fallback, src.rstrip("\n")


SPLIT_AT = 20     # 코드가 이보다 길면 이어지는 슬라이드로 나눕니다 (한 장에 20줄 이하, 작은 글씨를 피하려고)


def split_code(lines: list[str], is_c: bool = False) -> list[list[str]]:
    """긴 코드를 SPLIT_AT줄 이하 조각으로 나눕니다. 끊는 자리는 괄호 · 세 따옴표 문자열 밖이어야 하고,
    맨 바깥 문장 앞 > 클래스 안 메서드 앞 > 함수 안 문장 앞 순서로 좋아합니다.
    클래스 · 함수 중간에서 이어지는 조각에는 「class X:  # (이어서)」 같은 머리줄을 붙입니다. 나눌 자리가 없으면 그대로 한 조각."""
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    n = len(lines)
    if n <= SPLIT_AT + 2:                 # 21 ~ 22줄은 나누지 않고 글자만 조금 줄입니다
        return [lines]
    ind = lambda l: len(l) - len(l.lstrip())
    depth, tq, cost = 0, False, [None] * (n + 1)      # cost[i]: i번째 줄 앞에서 끊는 값 (None = 끊으면 안 됨)
    for i, l in enumerate(lines):
        if tq or (l.count('"""') + l.count("'''")) % 2:
            if (l.count('"""') + l.count("'''")) % 2:
                tq = not tq
            continue
        code = re.sub(r"(\"[^\"]*\"|'[^']*'|#.*$)" if not is_c else r"(\"[^\"]*\"|'[^']*'|//.*$)", "", l)
        prev = lines[i - 1] if i else ""
        if i and depth == 0 and l.strip() and not l.lstrip().startswith((")", "]", "}", "else", "elif", "except", "finally", ".")) \
                and not prev.rstrip().endswith(("\\", ",", "(", "[", "{", ":")) and not prev.lstrip().startswith("@"):
            blank = not prev.strip()
            if is_c or ind(l) == 0:
                cost[i] = -3 if blank else 0
            elif not is_c and l.lstrip().startswith(("def ", "async def ", "@")) and blank:
                cost[i] = 2
            elif not is_c and ind(prev) >= ind(l) and prev.strip():
                # 함수 몸통의 맨 바깥 문장 앞에서만 (if · for 블록 한가운데는 피합니다)
                d = next((ind(x) for x in reversed(lines[:i]) if x.strip() and ind(x) < ind(l)
                          and re.match(r"\s*(async def|def|class|if|elif|else|for|while|with|try|except|finally)\b", x)), None)
                if d is not None and re.match(r"\s*(async def|def)\b", next(x for x in reversed(lines[:i]) if x.strip() and ind(x) == d)) \
                        and ind(l) == d + 4:
                    cost[i] = 6 - (2 if l.lstrip().startswith("#") else 0)
        depth += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
        depth = max(depth, 0)
    def plan(k, worst):
        cuts, start = [], 0
        for j in range(1, k):
            target = start + (n - start) // (k - j + 1)
            eff = lambda i: i - start - next(b for b in range(i - start + 1) if b == i - start or lines[i - 1 - b].strip())
            cands = [i for i in range(start + 4, min(start + SPLIT_AT + 3, n - 3) + 1) if cost[i] is not None
                     and cost[i] <= worst and eff(i) <= SPLIT_AT and n - i <= SPLIT_AT * (k - j)]
            if not cands:
                return None
            i = min(cands, key=lambda i: abs(i - target) + cost[i])
            cuts.append(i); start = i
        return cuts if n - start <= SPLIT_AT else None
    k0 = -(-n // SPLIT_AT)
    cuts = plan(k0, 2) or plan(k0 + 1, 2) or plan(k0, 9) or plan(k0 + 1, 9)   # 함수 한가운데는 마지막 수단
    if cuts is None:
        return [lines]
    bounds = [0] + cuts + [n]
    parts = []
    for a, b in zip(bounds, bounds[1:]):
        part = lines[a:b]
        while part and not part[-1].strip():
            part = part[:-1]
        if a and not is_c and part and ind(part[0]) > 0:      # 클래스 · 함수 중간: 감싸는 머리줄을 다시 보여 줍니다
            heads, need = [], ind(part[0])
            for l in reversed(lines[:a]):
                if l.strip() and ind(l) < need and re.match(r"\s*(class|def|async def)\b", l):
                    heads.insert(0, l.rstrip() + "  # (이어서)" if not heads else l.rstrip())
                    need = ind(l)
                    if need == 0:
                        break
            if heads:
                heads[0] = heads[0] if heads[0].endswith("(이어서)") else heads[0] + "  # (이어서)"
                heads = [h if h.endswith("(이어서)") else h + "  # (이어서)" for h in heads]
                part = heads + part
        parts.append(part)
    return parts


# ---------------------------------------------------------------- 덱 만들기

class Deck:
    def __init__(self):
        self.slides = []      # dict(kind, html, notes, ch, title)
        self.ch = -1
        self.chapters = []

    def add(self, kind, body, notes=(), title=""):
        notes = [n for n in (notes if isinstance(notes, (list, tuple)) else [notes]) if n]
        self.slides.append(dict(kind=kind, html=body, notes="\n".join(notes), ch=self.ch, title=title))

    def brand_cover(self, spec, title):
        """편 표지 · 챕터 표지 · 끝: 노트북 슬라이드의 챕터 표지와 같은 디자인 (suanviz)."""
        self.add("raw", f'<div class="ss on s-chap">{_sv()._cover_html(spec)}</div>', spec.get("note", ""), title=title)

    def cover(self, ep, title, stage, chapters):
        self.ep, self.stage, self.all = ep, stage, list(chapters)
        self.brand_cover(dict(kind="cover", badge=ep, title=title,
                              sub="**One-Shot Learning 2027**" + (f" · {stage}" if stage else ""), chips=chapters), title)

    def toc(self, chapters):
        """목차 자리: 9층 가운데 이 편의 층이 켜지고 챕터가 차례로 펼쳐지는 「이번 편의 자리」 (suanviz)."""
        spec = dict(kind="journey", ep=self.ep, stage=self.stage, chapters=chapters, nums=getattr(self, "nums", None))
        if _sv()._stage_no(self.stage):
            self.add("raw", f'<div class="ss on s-jy">{_sv()._journey_html(spec)}</div>', title="목차")
            return
        rows = "".join(f'<li><em>{k + 1:02d}</em><span>{html.escape(t)}</span></li>' for k, t in enumerate(chapters))
        self.add("c", header("목차", f"챕터 {len(chapters)}개 · 처음부터 끝까지 한 편에") +
                 f'<div class="sb"><ol class="toc{" long" if len(chapters) > 12 else ""}">{rows}</ol></div>', title="목차")

    def goals(self, intro):
        cards = []
        for key, cls in (("이 강의에서 만들 것", "make"), ("학습 목표", "goal")):
            if key in intro:
                cards.append(f'<div class="card {cls}"><div class="ch">{key}</div><div class="cb">'
                             + ul([(0, t) for _, t in intro[key][0]]) + "</div></div>")
        if cards:
            self.add("c", header("이 강의에서 만들 것과 학습 목표") +
                     f'<div class="sb"><div class="cards c1 goals">{"".join(cards)}</div></div>', title="학습 목표")

    def section(self, title, sub, n=None, note=""):
        """n: 챕터 번호(정수) 또는 「오프닝」 같은 이름. 노트북의 <!-- chapter --> 표시를 그대로 씁니다."""
        self.ch += 1
        self.chapters.append(title)
        n = self.ch + 1 if n is None else n
        ctx = dict(stage=getattr(self, "stage", ""), chapters=getattr(self, "all", []), idx=self.ch, nums=getattr(self, "nums", None))
        self.brand_cover(dict(kind="chapter", n=n, title=title, sub=sub, note=note, ctx=ctx), title)

    def bullets(self, title, items, notes=()):
        parts = chunks(items)
        for k, part in enumerate(parts):
            t = title + (f" ({k + 1}/{len(parts)})" if len(parts) > 1 else "")
            self.add("c", header(t) + f'<div class="sb">{ul(part)}</div>', notes if k == 0 else (), title=t)

    def table(self, title, rows, notes=()):
        if rows:
            self.add("c", header(title) + f'<div class="sb">{table_html(rows)}</div>', notes, title=title)

    def figure(self, title, fig, notes=()):
        self.add("c", header(title) +
                 f'<div class="sb"><div class="fig"><template><div class="figbox">{fig}</div></template><div class="fig-host"></div></div></div>',
                 notes, title=title)

    def code(self, title, src, output, img, notes=()):
        csrc = c_source(src)
        lines = (csrc[0] if csrc else src).split("\n")
        parts = split_code(lines, bool(csrc))
        if len(parts) > 1:              # 길면 이어지는 슬라이드 여러 장으로: 결과는 마지막 장에만
            head = src.split("\n", 1)[0] + "\n" if csrc else ""
            for k, part in enumerate(parts):
                last = k == len(parts) - 1
                self.code(f"{title} ({k + 1}/{len(parts)})", head + "\n".join(part),
                          output if last else "", img if last else "",
                          (list(notes) + ["코드 전체:\n" + src]) if last else ())
            return
        shown = lines[:MAX_CODE] + (["# …"] if len(lines) > MAX_CODE else [])
        size = "" if len(shown) <= 14 else " sm" if len(shown) <= 22 else " xs"
        body = chr(10).join(shown)
        code = (f'<pre class="code{size} sh"><span class="lb">터미널</span>{shell_html(body)}</pre>' if is_shell(src)
                else f'<pre class="code{size}"><span class="lb">C · {html.escape(csrc[1])}</span>{highlight(body, "c")}</pre>' if csrc
                else f'<pre class="code{size}"><span class="lb">Python</span>{highlight(body)}</pre>')
        res = ""
        if output or img:
            res = ('<div class="out"><span class="lb">실행 결과</span>'
                   + (f"<pre>{html.escape(output)}</pre>" if output else "") + img + "</div>")
        self.add("c", header(title) + f'<div class="sb"><div class="codewrap{" two" if res else ""}">{code}{res}</div></div>',
                 list(notes) + ["코드 전체:\n" + src], title=title)

    def result(self, title, output, img, notes=()):
        """코드는 숨기고 실행 결과만 크게 보여 주는 슬라이드 (코드는 노트와 Colab에)."""
        body = ((f"<pre>{html.escape(output)}</pre>" if output else "") + img)
        self.add("c", header(title) + f'<div class="sb"><div class="resultwrap"><div class="out big">'
                 f'<span class="lb">실행 결과</span>{body}</div></div></div>', list(notes), title=title)

    def raw(self, spec):
        """노트북 슬라이드 셀의 한 장을 그대로 넣습니다 (같은 디자인, 같은 그림)."""
        self.add("raw", f'<div class="ss on {spec.get("cls", "")}">{spec["html"]}</div>', spec.get("note", ""),
                 title=plain(spec.get("title", "")) or "슬라이드")

    def end(self, ep, title, nxt=""):
        self.brand_cover(dict(kind="cover", badge=f"{ep} · 끝", title=title,
                              sub=f"다음 편 · {nxt}" if nxt else "끝까지 함께해 주셔서 고맙습니다",
                              foot="구독과 좋아요 · youtube.com/@suanlab · suanlab.com"), "끝")


def _inline(t: str) -> str:
    """스크립트 한 단락: 백틱은 code, **굵게**는 b로. 나머지는 이스케이프."""
    out = []
    for i, part in enumerate(re.split(r"(`[^`]+`)", t)):
        if i % 2:
            out.append("<code>" + html.escape(part[1:-1]) + "</code>")
        else:
            e = html.escape(part.replace("\\", ""))
            out.append(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", e))
    return "".join(out)


def load_script(path: Path) -> dict[int, dict]:
    """녹화 스크립트(script.md)를 슬라이드 번호별로 읽습니다.

    형식: `### [번호] 제목` 아래 단락들. 【 】로 시작하는 단락은 화면 동작, 나머지는 말할 내용입니다.
    """
    if not path.exists():
        return {}
    out, cur = {}, None
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
        b = block.strip()
        m = re.match(r"^###\s*\\?\[(\d+)\\?\]\s*(.*)$", b.split("\n")[0])
        if m:
            cur = int(m.group(1))
            out[cur] = dict(title=_inline(m.group(2).strip()), a=[], t=[])
            rest = "\n".join(b.split("\n")[1:]).strip()
            if not rest:
                continue
            b = rest
        if cur is None or re.match(r"#{1,6}\s", b):
            if b.startswith("## "):
                cur = None
            continue
        b = " ".join(x.strip() for x in b.split("\n"))
        (out[cur]["a"] if b.startswith("【") else out[cur]["t"]).append(_inline(b.strip("【】") if b.startswith("【") and b.endswith("】") else b))
    return out


def build_deck(nb) -> tuple[Deck, str, str]:
    head, stage, intro, items = chapter_items(nb)
    ep, title = (head.split(" ", 1) + [""])[:2]
    deck = Deck()
    deck.nums = [it.get("n") for it in items if it["kind"] == "section"]
    deck.cover(ep, title, stage, [it["title"] for it in items if it["kind"] == "section"])
    deck.toc([it["title"] for it in items if it["kind"] == "section"])
    deck.goals(intro)
    last_title, pending, nxt, sec = "", [], "", None

    def flush():
        nonlocal sec
        if sec:
            deck.section(*sec)
            sec = None

    for n_it, it in enumerate(items):
        k = it["kind"]
        if k != "section" and not (k == "md" and not it["src"].strip()) and k != "slides":
            flush()
        if k == "section":
            flush()
            sec = (it["title"], it["sub"], it.get("n"))   # 바로 뒤 슬라이드 셀의 챕터 표지와 합칩니다
            last_title = it["title"]
        elif k == "slides":
            for sp in slide_specs(nb.cells[it["cell"]]):
                if sp.get("kind") == "chapter":
                    t, sb, num = sec if sec else (plain(sp["title"]), "", None)
                    deck.section(t, sb or plain(sp.get("sub", "")), sp.get("n", num), sp.get("note", ""))
                    sec = None
                else:
                    flush()
                    deck.raw(sp)
        elif k == "heading":
            last_title = it["title"]
        elif k == "md":
            if it["title"].startswith("다음 편"):
                m = re.search(r"\*\*(.+?)\*\*", it["src"])
                if m:
                    nxt = plain(m.group(1))[:60]
            bullets, tables, notes = parse_md_block(it["src"])
            t = it["title"] or last_title
            if bullets:
                deck.bullets(t, bullets, pending + notes)
                notes, pending = [], []
            for tb in tables:
                deck.table(t, tb, pending + notes)
                notes, pending = [], []
            if not bullets and not tables and notes:
                nxt_kind = items[n_it + 1]["kind"] if n_it + 1 < len(items) else ""
                short = [n for n in notes if len(n) < 160][:5]
                if nxt_kind in ("figure", "code", "result"):
                    pending = notes          # 그림·코드 앞의 안내 문장은 그 슬라이드의 노트로
                elif short and it["title"] != last_title:
                    deck.bullets(t, [(0, n) for n in short], notes)
        elif k == "figure":
            fig, fnotes = figure_html(nb.cells[it["cell"]])
            if fig:
                deck.figure(it["title"], fig, pending + ([fnotes] if fnotes else []))
                pending = []
        elif k == "result":
            t0, body = code_title(it["src"], last_title)
            out, img = code_output(nb.cells[it["cell"]], limit=24)
            deck.result(it["title"] or t0, out, img, pending + ["코드 (Colab에 있음):\n" + it["src"]])
            pending = []
        elif k == "code":
            t, body = code_title(it["src"], last_title)
            t = it.get("title") or t
            if nb.cells[it["cell"]].metadata.get("result_apart"):
                # 코드와 결과를 한 장에 넣으면 글자가 너무 작아지는 셀: 코드 한 장 + 결과 한 장
                out, img = code_output(nb.cells[it["cell"]], limit=24)
                deck.code(t, body, "", "", pending)
                if out or img:
                    deck.result(f"{t} · 결과", out, img, ["코드 (앞 장):\n" + it["src"]])
            elif nb.cells[it["cell"]].metadata.get("slide_no_output"):
                deck.code(t, body, "", "", pending)          # 결과는 안내 문장뿐인 셀: 코드만 넓게
            else:
                out, img = code_output(nb.cells[it["cell"]])
                deck.code(t, body, out, img, pending)
            pending = []
    flush()
    deck.end(ep, title, nxt)
    return deck, ep, title


# ---------------------------------------------------------------- HTML

CSS = r"""
:root{--sky:#427EF0;--navy:#003096;--navy-dk:#001A5C;--purple:#6D319E;--violet:#A842EA;--yellow:#FCC000;--gray:#A2A2A2;
--ink:#1A1F36;--soft:#555D70;--tint:#EEF4FE;--line:#CFDDFB;--line2:#E3E9F6;--bg:#fff;--bg-soft:#F4F7FD;--code-bg:#0B1A3F;--code-fg:#E6ECFA;--sc:1}
*{box-sizing:border-box}
html,body{margin:0;height:100%;overflow:hidden;background:var(--bg-soft);color:var(--ink);
font-family:'Noto Sans KR','Apple SD Gothic Neo','Malgun Gothic',system-ui,sans-serif;-webkit-font-smoothing:antialiased}
a{color:inherit}
.topbar{position:fixed;inset:0 0 auto 0;height:56px;z-index:100;background:var(--bg);border-bottom:1px solid var(--line2);padding:0 18px;display:flex;align-items:center;gap:14px}
.brand{display:flex;align-items:center;gap:8px;font-weight:800;font-size:15px;white-space:nowrap;text-decoration:none}
.brand svg{width:30px;height:30px}.brand .sl{color:var(--navy)}.brand i{color:var(--gray);font-style:normal}
.k1{color:var(--sky)}.k2{color:var(--navy)}.k3{color:var(--purple)}
.tb-title{color:var(--soft);font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.tb-nav{margin-left:auto;display:flex;gap:7px;align-items:center;flex-shrink:0}
.tb-stat{font-size:12px;color:var(--soft);font-variant-numeric:tabular-nums;margin-right:4px}.tb-stat b{color:var(--ink)}
:root{color-scheme:light}
.btn{background:none;border:1px solid var(--line);color:var(--soft);padding:6px 11px;border-radius:7px;font:inherit;font-size:12px;cursor:pointer}
.btn:hover,.btn:focus-visible{border-color:var(--sky);color:var(--navy);outline:none}.btn.on{background:var(--tint);color:var(--navy);border-color:var(--sky)}
.prog{position:fixed;top:56px;left:0;right:0;height:3px;background:var(--line2);z-index:50}.prog i{display:block;height:100%;width:0;background:linear-gradient(90deg,var(--sky),var(--navy));transition:width .25s}
.deck{position:fixed;inset:59px 0 0 0;overflow:hidden}
body.clean .topbar,body.clean .prog{display:none}body.clean .deck{inset:0}
body.full{background:#000}body.full .topbar,body.full .prog,body.full .help,body.full .notes{display:none!important}body.full .deck{inset:0}
body.full .deck>section{box-shadow:none;border-radius:0}
.deck>section{position:absolute;top:50%;left:50%;width:1280px;height:720px;padding:44px 64px 74px;background:var(--bg);overflow:hidden;
box-shadow:0 8px 32px rgba(0,48,150,.12);border-radius:6px;transform:translate(-50%,-50%) scale(var(--sc));display:none;flex-direction:column}
.deck>section.active{display:flex}
canvas{display:block}.bgc{position:absolute;inset:0;width:100%;height:100%}.mor{position:absolute;right:30px;bottom:70px;width:560px;height:280px}
.lbar{position:absolute;left:0;top:0;bottom:0;width:8px;background:linear-gradient(var(--sky),var(--navy) 60%,var(--purple))}
.wm{position:absolute;top:24px;right:30px;display:flex;align-items:center;gap:6px;font-weight:800;font-size:14px;color:var(--navy);opacity:.9}.wm svg{width:24px;height:24px}
.num{position:absolute;bottom:20px;right:30px;font-size:12px;color:var(--soft);font-variant-numeric:tabular-nums}.num b{color:var(--ink)}
.rail{position:absolute;left:64px;right:130px;bottom:20px;display:flex;gap:5px;align-items:flex-end}
.rail span{flex:1;min-width:0}.rail em{display:block;font-style:normal;font-size:11px;color:var(--sky);font-weight:700;margin-bottom:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;visibility:hidden}
.rail .now{flex:3}.rail .now em{visibility:visible}.rail i{display:block;height:3px;border-radius:2px;background:linear-gradient(90deg,var(--sky) calc(var(--f)*100%),var(--line2) 0)}
.sh{margin-bottom:20px;padding-right:130px}
.st{margin:0;font-size:34px;line-height:1.22;font-weight:800;color:var(--navy);letter-spacing:-.6px}
.ss{font-size:18px;color:var(--soft);margin-top:8px}
.sb{flex:1;min-height:0;display:flex;flex-direction:column}
b{font-weight:800;color:var(--navy)}
code{font-family:'JetBrains Mono',Consolas,monospace;font-size:.88em;background:var(--tint);color:var(--purple);border-radius:5px;padding:1px 6px}
.pts{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:8px}
.pts li{position:relative;padding:10px 16px 10px 36px;font-size:23px;line-height:1.5;border-radius:10px;border-left:4px solid transparent}
.pts li::before{content:"";position:absolute;left:14px;top:24px;width:9px;height:9px;border-radius:50%;background:var(--sky)}
.pts li.l1{margin-left:34px;font-size:20px;color:var(--soft);padding-top:4px;padding-bottom:4px}.pts li.l1::before{background:none;border:2px solid var(--gray);width:7px;height:7px;top:17px}
.pts li:nth-child(odd):not(.l1){background:var(--bg-soft)}
.tbl{width:100%;border-collapse:collapse;font-size:19px}
.tbl th{background:var(--navy);color:#fff;text-align:left;padding:11px 15px;font-weight:700;font-size:16px}
.tbl th:first-child{border-radius:9px 0 0 0}.tbl th:last-child{border-radius:0 9px 0 0}
.tbl td{padding:11px 15px;border-bottom:1px solid var(--line2);line-height:1.45;vertical-align:top}
.tbl tr:nth-child(even) td{background:var(--tint)}.tbl td:first-child{font-weight:700;color:var(--navy)}
.toc{list-style:none;margin:0;padding:0;columns:2;column-gap:40px}
.toc li{break-inside:avoid;display:flex;gap:16px;align-items:baseline;padding:12px 0;border-bottom:1px solid var(--line2);font-size:22px;font-weight:600}
.toc em{font-style:normal;font-family:'JetBrains Mono',monospace;font-weight:700;color:var(--sky);font-size:18px}
.toc.long{columns:3;column-gap:28px}.toc.long li{padding:7px 0;font-size:18px;gap:10px}.toc.long em{font-size:15px}
.cards{display:grid;gap:22px}.cards.goals{gap:14px}.cards.goals .card .ch{padding:9px 20px}.cards.goals .cb{padding-top:10px;padding-bottom:10px}.cards.goals .pts{gap:2px}.cards.goals .card .pts li{padding:3px 12px 3px 30px;margin:0;line-height:1.42}.cards.goals .card .pts li::before{top:14px}.c1{grid-template-columns:1fr}.c2{grid-template-columns:1fr 1fr}
/* 카드형 블록(sv.block의 cards)은 제목 아래 남는 높이의 가운데에 둡니다. 뒤에 강조 상자가 있으면 그 상자는 맨 아래로 */
.s-raw .s-bd>.s-cds{margin-block:auto}
.deck>section .ss.tight .s-bd{gap:10px;margin-top:10px}.deck>section .ss.tight .s-pts{gap:4px}
.deck>section .ss.tight .s-pts li{padding:6px 16px 6px 38px;line-height:1.42}.deck>section .ss.tight .s-pts li::before{top:20px}
.deck>section .ss.tight .s-tbl th,.deck>section .ss.tight .s-tbl td{padding:7px 15px}
.deck>section .ss.tighter .s-pts li{font-size:22px;padding:5px 16px 5px 38px}.deck>section .ss.tighter .s-pts li::before{top:18px}
.deck>section .ss.tighter .s-tbl{font-size:18.5px}.deck>section .ss.tighter .s-tbl th,.deck>section .ss.tighter .s-tbl td{padding:5px 14px}
.card{border:1px solid var(--line);border-radius:14px;overflow:hidden;display:flex;flex-direction:column}
.card .ch{color:#fff;font-weight:800;font-size:20px;padding:13px 20px;background:var(--navy)}.card.goal .ch{background:var(--purple)}
.card .cb{padding:14px 16px}.card .pts li{font-size:19px;padding:6px 12px 6px 30px;background:none!important}.card .pts li::before{left:10px;top:17px}
.fig{flex:1;min-height:0;position:relative}
.fig-host{position:absolute;inset:0;display:flex;justify-content:center;align-items:flex-start;overflow:hidden}
.fig-host>*{transform-origin:top center;width:100%;flex:none;margin:0!important}.fig-host .sv>.title{display:none}.fig-host .sv{background:transparent!important;padding:0!important;max-width:none!important;border-radius:0!important}.fig-host .sv .panel{background:transparent!important;border:0!important;padding:0!important;box-shadow:none!important}.fig-host .sv .bar.needjs{display:none!important}.figbox{overflow:hidden}.figbox .fa{font-style:normal;font-family:system-ui,sans-serif}
.fa-play:before{content:"▶"}.fa-pause:before{content:"❚❚"}.fa-step-forward:before{content:"▶|"}.fa-step-backward:before{content:"|◀"}
.fa-fast-forward:before{content:"▶▶|"}.fa-fast-backward:before{content:"|◀◀"}.fa-minus:before{content:"−"}.fa-plus:before{content:"+"}
.fa-play.fa-flip-horizontal:before{content:"◀"}.figbox img{max-width:100%;height:auto}.figbox>.png{display:block;margin:0 auto}.fig-host>img.png,.out img.png{width:auto;max-width:100%;max-height:100%;object-fit:contain}
.codewrap{flex:1;min-height:0;display:flex;gap:22px;align-items:flex-start}.codewrap>*{max-height:100%}.codewrap.two>pre.code{flex:1.45}.resultwrap{flex:1;min-height:0;display:flex;align-items:center;justify-content:center}.resultwrap>.out{flex:none;max-width:100%;max-height:100%;padding:44px 36px 28px}.out.big pre{font-size:24px;line-height:1.6}
pre.code.sh .gp{color:#7FD1FF;font-weight:700}pre.code.sh .nb{color:#FFE27A;font-weight:700}
.codewrap.stack{flex-direction:column;align-items:stretch;gap:14px}.codewrap.stack>pre.code{flex:0 0 auto;max-height:62%}.codewrap.stack>.out{flex:0 1 auto;min-height:0;width:100%}.codewrap.stack>.out:has(img.png){flex:1 1 0}
pre{margin:0;position:relative}
.code{flex:1;min-width:0;background:var(--code-bg);color:var(--code-fg);border-radius:14px;padding:38px 24px 20px;font:400 19px/1.62 'JetBrains Mono',Consolas,monospace;white-space:pre-wrap;overflow:hidden;overflow-wrap:anywhere;border-left:5px solid var(--yellow)}
.code.sm{font-size:16px}.code.xs{font-size:13.5px;line-height:1.5}
.lb{position:absolute;top:10px;left:24px;font:700 11px 'Noto Sans KR',sans-serif;letter-spacing:2px;color:var(--yellow);text-transform:uppercase}
.out{flex:1;min-width:0;background:var(--bg-soft);border:1px solid var(--line);border-radius:14px;padding:38px 20px 18px;position:relative;overflow:hidden;display:flex;flex-direction:column;gap:10px}
/* 결과에 그림이 있으면 결과 칸을 코드 칸 높이까지 늘리고, 그림은 글자 결과 아래 남는 자리에 맞춰 줄입니다 */
.codewrap>.out:has(img.png){align-self:stretch}.plotfig{width:100%;min-width:0}.codewrap>.out:has(.plotfig){align-self:stretch;flex:1.3}.dfout{overflow:hidden;flex:none}.dfout+.dfout{margin-top:8px}.dfout table{border-collapse:collapse;font:15px/1.35 "JetBrains Mono",ui-monospace,monospace;color:var(--ink)}.dfout th,.dfout td{padding:4px 10px;text-align:right;border-bottom:1px solid var(--line2);white-space:nowrap}.dfout thead th{color:var(--navy);font-weight:700;border-bottom:2px solid var(--line);background:var(--tint)}.dfout tbody th{color:var(--soft);font-weight:600;text-align:left}.dfout tbody tr:nth-child(even) td{background:#F8FAFF}.out.big .dfout table{font-size:18px}.resultwrap>.out:has(>img.png){width:100%;height:100%}.resultwrap>.out>img.png{object-position:center}.out img.png{flex:1 1 0;min-height:0;width:100%;max-height:none;object-fit:contain;object-position:center top}.out>pre{flex:none}
.out .lb{color:var(--purple)}.out pre{font:400 16px/1.55 'JetBrains Mono',Consolas,monospace;white-space:pre;overflow:hidden;color:var(--ink)}
.code .k,.code .kn,.code .kc,.code .kd,.code .ow{color:#7FB0FF;font-weight:600}.code .s,.code .s1,.code .s2,.code .sa,.code .si,.code .se{color:#FFD666}
.code .sd{color:#B9C3DA}.code .c,.code .c1,.code .cm,.code .ch{color:#8B97B5;font-style:italic}.code .mi,.code .mf,.code .mh{color:#D3A6FF}
.code .nf,.code .fm{color:#8FE3C8}.code .nb,.code .bp{color:#9CC0FF}.code .nc{color:#8FE3C8;font-weight:700}.code .o{color:#C9D4EE}
.s-cover,.s-part,.s-end{background:radial-gradient(ellipse 90% 120% at 18% 30%,#0A3BA8 0,var(--navy) 38%,var(--navy-dk) 100%)!important;color:#fff;justify-content:center}
.s-part{background:radial-gradient(ellipse 90% 120% at 18% 30%,#2A3FB0 0,#1B2D8F 40%,#120F4E 100%)!important}
.s-cover>*:not(canvas):not(.rail):not(.num):not(.stripe),.s-part>*:not(canvas):not(.rail):not(.num):not(.stripe),.s-end>*:not(canvas):not(.rail):not(.num):not(.stripe){position:relative}
.cv-brand{display:flex;align-items:center;gap:14px;font-size:19px;font-weight:800;margin-bottom:26px}
.cv-brand svg{width:54px;height:54px}.cv-brand a{text-decoration:none;color:#fff}.cv-brand i{color:var(--gray);font-style:normal;margin:0 8px}
.cv-brand .k1{color:#8FB5FF}.cv-brand .k2{color:#fff}.cv-brand .k3{color:#D9B6FF}
.lg.w .dz{stroke:rgba(255,255,255,.45);stroke-width:6;stroke-dasharray:7 7;stroke-linecap:round}.lg.w .sp{fill:none;stroke:#fff;stroke-width:13;stroke-linejoin:round;stroke-linecap:round}
.lg.w .nd{fill:var(--navy);stroke:#fff;stroke-width:7}.lg.w .ng{fill:var(--navy);stroke:var(--gray);stroke-width:6}
.lg .dz{stroke:#A2A2A2;stroke-width:6;stroke-dasharray:7 7}.lg .sp{fill:none;stroke:#003096;stroke-width:13;stroke-linejoin:round;stroke-linecap:round}
.lg .nd{fill:#fff;stroke:#003096;stroke-width:7}.lg .ng{fill:#fff;stroke:#A2A2A2;stroke-width:6}
.kick{color:#BFD3FB;font-size:14px;font-weight:800;letter-spacing:3px;margin-bottom:16px}
.s-cover h1,.s-end h1{font-size:60px;line-height:1.16;font-weight:900;margin:0 0 18px;letter-spacing:-1.5px;max-width:880px}
.s-part h1{font-size:66px;line-height:1.14;font-weight:900;margin:0 0 20px;letter-spacing:-1.8px;max-width:820px}
.s-part h1 b,.s-part .cv-sub b{color:#fff}
.ep{display:inline-block;background:#fff;color:var(--navy);border-radius:12px;padding:2px 16px 6px;margin-right:18px;box-shadow:6px 6px 0 var(--yellow);font-size:.82em}
.cv-sub{font-size:23px;font-weight:400;color:#D6E2FD;margin-bottom:26px;max-width:760px;line-height:1.5}.cv-sub code{background:rgba(255,255,255,.14);color:#FFE38A}
.acc{width:84px;height:5px;background:var(--yellow);border-radius:3px;margin-bottom:22px}
.cv-by{font-size:16px;color:#BFD3FB}
.chips{display:flex;flex-wrap:wrap;gap:8px;max-width:760px}.chips span{border:1px solid rgba(255,255,255,.28);border-radius:999px;padding:4px 13px;font-size:13px;font-weight:700;color:#E3ECFF;background:rgba(255,255,255,.07)}
.stripe{position:absolute!important;left:0;right:0;bottom:0;height:8px;display:grid;grid-template-columns:1fr 1fr 1fr}
.stripe i:nth-child(1){background:var(--sky)}.stripe i:nth-child(2){background:var(--yellow)}.stripe i:nth-child(3){background:var(--purple)}
.s-part .rail em{color:#BFD3FB}.s-part .num,.s-cover .num,.s-end .num{color:#BFD3FB}.s-part .num b,.s-cover .num b,.s-end .num b{color:#fff}
section.active .an{animation:up .6s cubic-bezier(.2,.7,.2,1) both;animation-delay:calc(var(--i)*70ms + 80ms)}
@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
.notes{position:fixed;left:0;right:0;bottom:0;max-height:34vh;overflow:auto;z-index:120;background:rgba(11,26,63,.96);color:#E6ECFA;
padding:14px 22px 18px;font-size:15px;line-height:1.65;white-space:pre-wrap;display:none;border-top:3px solid var(--yellow)}
body.shownotes .notes{display:block}.notes h4{margin:0 0 6px;font-size:12px;letter-spacing:2px;color:var(--yellow)}
/* 글자를 끌어서 선택하면 라임색 형광펜처럼 */
::selection{background:rgba(190,242,60,.85);color:inherit}::-moz-selection{background:rgba(190,242,60,.85);color:inherit}
.spot{position:fixed;inset:0;z-index:80;pointer-events:none;opacity:0;transition:opacity .18s;
  background:radial-gradient(circle calc(200px * var(--sc,1)) at var(--x,50%) var(--y,50%),rgba(0,0,0,0) 0,rgba(0,0,0,0) 92%,rgba(8,12,28,.7) 100%)}
body.spotting .spot{opacity:1}body.spotting,body.spotting *{user-select:none;-webkit-user-select:none}
.help{position:fixed;right:16px;bottom:14px;font-size:11.5px;color:var(--soft);z-index:60;opacity:.8}body.clean .help{display:none}
@media (prefers-reduced-motion:reduce){section.active .an{animation:none}.prog i{transition:none}}
@media (max-width:720px){.tb-title,.help,.brand span.t{display:none}}
@media print{@page{size:1280px 720px;margin:0}
html,body{height:auto;overflow:visible;background:#fff}.topbar,.prog,.notes,.help{display:none!important}
.deck{position:static}.deck>section{display:flex!important;position:relative;top:auto;left:auto;transform:none;box-shadow:none;border-radius:0;page-break-after:always;break-after:page}
.an{animation:none!important}.fig-host .bar,.fig-host .hint{display:none!important}}
"""

JS = r"""
(function(){'use strict';
var deck=document.getElementById('deck'),S=[].slice.call(deck.children),N=S.length,cur=-1,scale=1,raf=0,t0=0;
var RM=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches,FV=0;
var NOTES=JSON.parse(document.getElementById('notes-data').textContent);
var CH=JSON.parse(document.getElementById('chapters-data').textContent);
var first={},last={};S.forEach(function(s,i){var c=+s.dataset.ch;if(c>=0){if(first[c]==null)first[c]=i;last[c]=i}});
S.forEach(function(s,i){var c=+s.dataset.ch,h='';
  if(c>=0&&!s.classList.contains('s-end')){h='<div class="rail" aria-hidden="true">'+CH.map(function(n,j){var f=j<c?1:j>c?0:(i-first[j]+1)/(last[j]-first[j]+1);
    return '<span class="'+(j===c?'now':'')+'"><em>'+n+'</em><i style="--f:'+f.toFixed(3)+'"></i></span>'}).join('')+'</div>'}
  s.insertAdjacentHTML('beforeend',h+'<div class="num"><b>'+(i+1)+'</b> / '+N+'</div>');
  var n=0;[].forEach.call(s.querySelectorAll('.an,.sh,.sb>*,.pts>li,.toc>li,.tbl tbody tr'),function(e){e.classList.add('an');e.style.setProperty('--i',n++)});
});
/* ---------- 그림: 보이는 슬라이드에만 붙였다 떼기 (suanviz는 떼면 타이머를 스스로 멈춥니다) ---------- */
function mount(s,final){[].forEach.call(s.querySelectorAll('.fig,.s-fig'),function(f){var host=f.querySelector('.fig-host,.s-fh');if(host.childElementCount)return;
  host.innerHTML=f.querySelector('template').innerHTML;
  [].forEach.call(host.querySelectorAll('script'),function(o){var n=document.createElement('script');[].forEach.call(o.attributes,function(a){n.setAttribute(a.name,a.value)});n.text=o.text;o.replaceWith(n)});
  var el=host.firstElementChild;if(!el)return;var sv=el.querySelector('.sv');
  /* 그림을 상자에 꼭 맞게: 작으면 키우고(최대 1.7배) 크면 줄입니다. 키울 때는 그만큼 좁게 그려 글자도 함께 커집니다 */
  /* 그림을 상자에 꼭 맞게: 배율 k로 그릴 때 폭을 w/k로 주어 글자도 함께 커지게 하고, 맞는 가장 큰 k를 이분 탐색으로 찾습니다 */
  /* 그림을 자리에 맞게: 맞추는 동안은 감춰 두었다가 최종 크기에서 한 번만 보여 줍니다.
     (폭이 바뀔 때마다 그림이 다시 그려지고 애니메이션이 처음부터 시작되므로, 그 과정이 보이면 깜박입니다) */
  var k=1;el.style.visibility='hidden';
  function fit(){var h=host.clientHeight,w=host.clientWidth,lo=.4,hi=1.7,i=0;if(!h||!w||!el.isConnected)return;
    /* 폭에 따라 줄 수가 바뀌는 그림(단계 흐름)은 한 줄에 들어가는 최소 폭(data-minw)보다 좁게 그리지 않습니다 */
    var mw=+(el.dataset&&el.dataset.minw)||0;[].forEach.call(el.querySelectorAll('[data-minw]'),function(e){mw=Math.max(mw,+e.dataset.minw||0)});
    if(mw)hi=Math.max(1,Math.min(hi,w/mw));
    function set(q){el.style.width=(w/q)+'px';el.style.transform='scale('+q.toFixed(4)+')'}
    function ok(q){return (el.scrollHeight||1)*q<=h+1&&el.scrollWidth<=w/q+2&&!wide()}
    function wide(){var c=el.querySelectorAll('code,pre');for(var j=0;j<c.length;j++)if(c[j].scrollWidth>c[j].clientWidth+1)return true;return false}
    function done(q){k=q;set(q);requestAnimationFrame(function(){var eh=el.scrollHeight;if(eh*q>h)el.style.transform='scale('+(h/eh).toFixed(4)+')';
      mid();el.style.visibility='visible'})}
    set(hi);
    (function loop(){requestAnimationFrame(function(){requestAnimationFrame(function(){if(!el.isConnected)return;
      if(i===0&&ok(hi)){done(hi);return}
      var q=(lo+hi)/2;if(i>0){if(ok(q))lo=q;else hi=q}
      if(++i<8){set((lo+hi)/2);loop();return}
      done(lo)})})})()}
  /* 애니메이션(sv.play)과 높이가 일정한 그림(흐름 · 계층 · 막대 · 카드 · 메시지 · 그래프 …)은 남는 높이의 가운데에 둡니다 */
  function mid(){var r=el.querySelector('.sv')||el,c=/^sv-(pipe|stack|bars|cards|seq|heat|loop|tl|cmp|graph)-/.test(r.id||'');
    if(!el.querySelector('.sv-play')&&!c)return;var m=/scale\(([\d.]+)\)/.exec(el.style.transform),q=m?+m[1]:1;
    el.style.setProperty('margin-top',Math.max(0,(host.clientHeight-el.scrollHeight*q)/2)+'px','important')}
  /* 글꼴이 늦게 들어와 높이가 늘면 폭은 그대로 두고(다시 그리지 않고) 배율만 줄입니다 */
  function guard(){if(!el.isConnected)return;var h=host.clientHeight,eh=el.scrollHeight;if(eh*k>h+1)el.style.transform='scale('+(h/eh).toFixed(4)+')';mid()}
  setTimeout(fit,60);setTimeout(guard,1500);
  /* 단계를 넘기며 그림이 자라면(명령 결과 · 터미널 줄이 늘어남) 그때마다 배율을 다시 줄여 아래가 잘리지 않게 합니다 */
  if(window.ResizeObserver)setTimeout(function(){if(!el.isConnected)return;new ResizeObserver(function(){guard()}).observe(el)},1600);
  if(final)setTimeout(function(){var a=step(s);if(a&&a.n)a.show(a.n-1,'jump')},120);})}
function shrink(s){
  /* 글머리 · 표 슬라이드가 슬라이드 아래로 넘치면 줄 간격 · 여백을 줄이고(tight), 그래도 넘치면 글자를 조금 줄입니다(tighter) */
  [].forEach.call(s.querySelectorAll('.ss'),function(ss){var bd=ss.querySelector('.s-bd');if(!bd||!bd.clientHeight)return;
    ss.classList.remove('tight','tighter');function over(){return bd.scrollHeight>bd.clientHeight+2}
    if(over())ss.classList.add('tight');if(over())ss.classList.add('tighter')});
  /* 실행 결과는 16px에서 시작해 14px까지만 줄입니다. 그래도 줄이 칸보다 길면 결과를 코드 아래(슬라이드 폭 전체)로 옮기고,
     그때도 넘치면 마지막에만 줄을 바꿉니다. 코드 칸은 높이에 맞춰 줄입니다. */
  function fsz(t){return parseFloat(getComputedStyle(t).fontSize)}
  function fitH(e,t,min){var fs=fsz(t);while(e.scrollHeight>e.clientHeight+1&&fs>min){fs-=.5;t.style.fontSize=fs+'px'}}
  function wideOut(t){return t.scrollWidth>t.clientWidth+1}
  [].forEach.call(s.querySelectorAll('.codewrap'),function(w){var o=w.querySelector('.out pre');
    if(o){o.style.fontSize='';var fs=fsz(o);while(wideOut(o)&&fs>14){fs-=.5;o.style.fontSize=fs+'px'}
      if(wideOut(o)&&w.classList.contains('two')){
        /* 결과를 코드 아래로 옮겨 보고, 그러면 코드가 14px보다 작아져야 할 만큼 길면 되돌립니다 */
        w.classList.add('stack');var c=w.querySelector('pre.code'),cs=c?fsz(c):16;
        if(c){fitH(c,c,14);if(c.scrollHeight>c.clientHeight+1){w.classList.remove('stack');c.style.fontSize=''}}
        if(w.classList.contains('stack')){o.style.fontSize='20px';fs=20;while(wideOut(o)&&fs>14){fs-=.5;o.style.fontSize=fs+'px'}}}
      /* 결과까지 합쳐 자리를 넘치면 결과 글자를 줄입니다 (12px까지) */
      var box=w.closest('.sb')||w,ob=o.closest('.out')||o;function past(){if(ob.querySelector('img.png'))return false;return ob.getBoundingClientRect().bottom>box.getBoundingClientRect().bottom+1}
      while(past()&&fs>12){fs-=.5;o.style.fontSize=fs+'px'}
      if(wideOut(o))o.style.whiteSpace='pre-wrap'}});
  /* 그림 결과: 옆에 두면 작게 보이는 가로로 긴 그림은, 코드를 14px 이상으로 지킬 수 있을 때 코드 아래(전체 폭)로 옮깁니다 */
  [].forEach.call(s.querySelectorAll('.codewrap.two'),function(w){var im=w.querySelector('.out img.png'),c=w.querySelector('pre.code');
    if(!im||!c||w.querySelector('.out pre')||w.classList.contains('stack')||!im.naturalWidth)return;
    function area(){var r=im.getBoundingClientRect(),a=im.naturalWidth/im.naturalHeight,h=Math.min(r.height,r.width/a);return h*h*a}
    var a0=area();w.classList.add('stack');c.style.fontSize='';fitH(c,c,14);
    if(c.scrollHeight>c.clientHeight+1||area()<a0*1.2){w.classList.remove('stack');c.style.fontSize=''}});
  /* pandas 표: 결과 칸보다 넓으면 코드 아래(전체 폭)로 옮기고, 그래도 넘치면 표 글자를 12px까지 줄입니다 */
  [].forEach.call(s.querySelectorAll('.codewrap'),function(w){var d=w.querySelectorAll('.dfout table'),o=w.querySelector('.out');if(!d.length||!o)return;
    function wide(){return [].some.call(d,function(t){return t.scrollWidth>o.clientWidth-30})}
    function low(){var b=o.getBoundingClientRect().bottom;return [].some.call(d,function(t){return t.getBoundingClientRect().bottom>b-8})}
    if(wide()&&w.classList.contains('two')&&!w.classList.contains('stack')){w.classList.add('stack');var c=w.querySelector('pre.code');
      if(c){fitH(c,c,14);if(c.scrollHeight>c.clientHeight+1){w.classList.remove('stack');c.style.fontSize=''}}}
    var fs=15;while((wide()||low())&&fs>12){fs-=.5;[].forEach.call(d,function(t){t.style.fontSize=fs+'px'})}});
  [].forEach.call(s.querySelectorAll('.resultwrap .out pre'),function(o){var fs=fsz(o);while(wideOut(o)&&fs>14){fs-=.5;o.style.fontSize=fs+'px'}if(wideOut(o))o.style.whiteSpace='pre-wrap'});
  [].forEach.call(s.querySelectorAll('pre.code'),function(e){fitH(e,e,10.5)});
  /* 블록 슬라이드의 코드가 길면 아래 진행 막대에 닿지 않을 때까지 글자를 줄입니다 (12px까지) */
  [].forEach.call(s.querySelectorAll('pre.s-code'),function(c){c.style.fontSize='';var fs=fsz(c),r=s.getBoundingClientRect(),lim=r.top+r.height*.9;
    while(c.getBoundingClientRect().bottom>lim&&fs>12){fs-=.5;c.style.fontSize=fs+'px'}});
  [].forEach.call(s.querySelectorAll('.out'),function(e){var t=e.querySelector('pre');if(t&&!e.querySelector('img.png'))fitH(e,t,12)});
  /* 그래도 결과 칸 아래가 잘리면 칸 안의 글자(텍스트 결과 · pandas 표)를 함께 같은 비율로 더 줄입니다 (원래의 62%까지) */
  [].forEach.call(s.querySelectorAll('.out'),function(e){if(e.querySelector('img.png'))return;
    var ts=[].slice.call(e.querySelectorAll('pre,.dfout table'));if(!ts.length)return;
    var f0=ts.map(function(t){return fsz(t)}),q=1;function over(){return e.scrollHeight>e.clientHeight+1}
    while(over()&&q>.62){q-=.02;ts.forEach(function(t,i){t.style.fontSize=(f0[i]*q).toFixed(2)+'px'})}})}
function unmount(s){[].forEach.call(s.querySelectorAll('.fig-host,.s-fh'),function(h){h.innerHTML=''})}
function step(s){var r=s.querySelector('.fig-host .sv,.s-fh .sv');return r&&r._svStep||null}
/* ---------- 캔버스: 점 들판과 글자로 모이는 점 ---------- */
var FF='"Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif',TAU=6.2832;
function E(x){return x<=0?0:x>=1?1:1-Math.pow(1-x,3)}
function rnd(s){s=s||1;return function(){return (s=s*16807%2147483647)/2147483647}}
function dot(g,x,y,r,c,a){g.globalAlpha=a==null?1:a;g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,TAU);g.fill();g.globalAlpha=1}
function sample(wd,w,h,N){var c=document.createElement('canvas');c.width=w;c.height=h;var g=c.getContext('2d'),fs=h*.62;g.font='800 '+fs+'px '+FF;
  var m=g.measureText(wd).width;if(m>w*.94){fs*=w*.94/m;g.font='800 '+fs+'px '+FF}g.textAlign='center';g.textBaseline='middle';g.fillText(wd,w/2,h/2);
  var d=g.getImageData(0,0,w,h).data,P=[],x,y,r=rnd(wd.length*131+wd.charCodeAt(0)),o=[],i;
  for(y=0;y<h;y+=4)for(x=0;x<w;x+=4)if(d[(y*w+x)*4+3]>128)P.push({x:x,y:y});for(i=0;i<N;i++)o.push(P.length?P[Math.floor(r()*P.length)]:{x:r()*w,y:r()*h});return o}
var FX={field:function(g,w,h,t,c,st){var n=46,L=130,i,j,P=[];
  if(!st.p){var r=rnd(c.seed||7);st.p=[];for(i=0;i<n;i++)st.p.push({x:r(),y:r(),a:r()*TAU,s:.4+r()*.8,r:1.5+r()*2.6,y2:r()<.12})}
  for(i=0;i<n;i++){var p=st.p[i];P.push({x:p.x*w+Math.sin(t*.22*p.s+p.a)*30,y:p.y*h+Math.cos(t*.18*p.s+p.a*2)*30,r:p.r,y2:p.y2})}
  g.strokeStyle='#8FB5FF';g.lineWidth=1;for(i=0;i<n;i++)for(j=i+1;j<n;j++){var dx=P[i].x-P[j].x,dy=P[i].y-P[j].y,d=Math.sqrt(dx*dx+dy*dy);
    if(d<L){g.globalAlpha=(1-d/L)*.3;g.beginPath();g.moveTo(P[i].x,P[i].y);g.lineTo(P[j].x,P[j].y);g.stroke()}}
  for(i=0;i<n;i++)dot(g,P[i].x,P[i].y,P[i].r,P[i].y2?'#FCC000':'#8FB5FF',.6)},
 morph:function(g,w,h,t,c,st){w=Math.round(w);h=Math.round(h);var N=560,W=c.words,cy=3.4,j;
  if(st.fv!==FV||st.w!==w){st.fv=FV;st.w=w;st.T=W.map(function(x){return sample(x,w,h,N)});var r=rnd(3);st.R=[];for(j=0;j<N;j++)st.R.push({x:r()*w,y:r()*h})}
  var i=Math.floor(t/cy)%W.length,k=E((t%cy)/1.4),A=t<cy?st.R:st.T[(i+W.length-1)%W.length],B=st.T[i];
  for(j=0;j<N;j++){var a=A[j],b=B[j];dot(g,a.x+(b.x-a.x)*k+Math.sin(t*1.3+j)*1.5,a.y+(b.y-a.y)*k+Math.cos(t*1.1+j*1.7)*1.5,1.9,j%9?'#BFD3FB':'#FCC000',.85)}}};
var CV=S.map(function(s,i){return [].map.call(s.querySelectorAll('canvas[data-fx]'),function(c){
  return {c:c,fx:c.dataset.fx,o:{words:c.dataset.words?JSON.parse(c.dataset.words):[],seed:5+i},st:{}}})});
function draw(now){var t=RM?60:Math.max(0,(now-t0)/1000);
  CV[cur].forEach(function(s){var c=s.c,w=c.clientWidth,h=c.clientHeight;if(!w||!h)return;
    var r=Math.min(3,(window.devicePixelRatio||1)*Math.max(1,scale)),W=Math.round(w*r),H=Math.round(h*r);if(c.width!==W||c.height!==H){c.width=W;c.height=H}
    var g=c.getContext('2d');g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);FX[s.fx](g,w,h,t,s.o,s.st)});
  if(!RM&&CV[cur].length)raf=requestAnimationFrame(draw)}
/* ---------- 이동 ---------- */
var FL=0;function flick(s){clearInterval(FL);var T=s.querySelectorAll('.s-dg text');if(!T.length||RM)return;
  FL=setInterval(function(){for(var k=0;k<14;k++){var t=T[Math.floor(Math.random()*T.length)];t.textContent=t.textContent==='0'?'1':'0';
    var q=Math.random();t.setAttribute('class',q<.07?'k1':q<.11?'k2':q<.135?'k3':'')}},150)}
function go(n){n=Math.max(0,Math.min(N-1,n));if(n===cur)return;
  if(cur>=0){S[cur].classList.remove('active');unmount(S[cur])}cur=n;S[cur].classList.add('active');mount(S[cur]);shrink(S[cur]);[].forEach.call(S[cur].querySelectorAll('.plotly-fig'),function(d){if(window.Plotly&&d._fullLayout)Plotly.Plots.resize(d)});flick(S[cur]);
  document.getElementById('stat').innerHTML='<b>'+(n+1)+'</b> / '+N;document.getElementById('bar').style.width=((n+1)/N*100)+'%';
  var nt=document.getElementById('notes');nt.innerHTML='<h4>발표자 노트 · '+(n+1)+'</h4>';nt.appendChild(document.createTextNode(NOTES[n]||'(노트 없음)'));
  try{history.replaceState(null,'','#s'+(n+1))}catch(e){}
  pUpd();
  cancelAnimationFrame(raf);t0=performance.now();raf=requestAnimationFrame(draw)}
function fwd(){var a=step(S[cur]);if(a&&a.cur+1<a.n){a.stop();a.show(a.cur+1,'next');return}go(cur+1)}
function back(){var a=step(S[cur]);if(a&&a.cur>0){a.stop();a.show(a.cur-1,'jump');return}go(cur-1)}
function fit(){var cl=document.body.classList,top=cl.contains('clean')||cl.contains('full')?0:59;scale=Math.min(innerWidth/1280,(innerHeight-top)/720)*(top?.97:1);
  document.documentElement.style.setProperty('--sc',scale)}
/* 전체 화면: 상단 바 · 진행 막대 · 안내 · 노트를 숨기고 슬라이드만 화면에 꽉 차게 */
function full(){try{var p=document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();if(p&&p.catch)p.catch(function(){})}catch(e){}}
document.addEventListener('fullscreenchange',function(){document.body.classList.toggle('full',!!document.fullscreenElement);fit()});
function tog(c,b){document.body.classList.toggle(c);if(b)document.getElementById(b).classList.toggle('on');fit()}
document.getElementById('bPrev').onclick=back;document.getElementById('bNext').onclick=fwd;
document.getElementById('bNotes').onclick=function(){tog('shownotes','bNotes')};document.getElementById('bFull').onclick=full;
/* 마우스 클릭으로는 넘기지 않습니다(키보드 · 버튼 · 터치 밀기로만). 길게 누르면 스포트라이트 */
var spot=document.getElementById('spot'),spT=0,spOn=false,spX=0,spY=0,spEat=false;
function spMove(x,y){spot.style.setProperty('--x',x+'px');spot.style.setProperty('--y',y+'px')}
function spStart(){spOn=true;spEat=true;spMove(spX,spY);document.body.classList.add('spotting');try{getSelection().removeAllRanges()}catch(e){}}
function spEnd(){clearTimeout(spT);spT=0;if(spOn){spOn=false;document.body.classList.remove('spotting')}}
deck.addEventListener('pointerdown',function(e){if(e.button!==0)return;if(e.target.closest('input,select,textarea'))return;
  spX=e.clientX;spY=e.clientY;spEat=false;clearTimeout(spT);spT=setTimeout(spStart,380)});
window.addEventListener('pointermove',function(e){if(spOn){spMove(e.clientX,e.clientY);e.preventDefault();return}
  if(spT&&Math.hypot(e.clientX-spX,e.clientY-spY)>8){clearTimeout(spT);spT=0}});
window.addEventListener('pointerup',spEnd);window.addEventListener('pointercancel',spEnd);window.addEventListener('blur',spEnd);
/* 스포트라이트를 켰다가 놓을 때 생기는 클릭은 버립니다(그림의 단계가 넘어가지 않게) */
window.addEventListener('click',function(e){if(spEat){spEat=false;e.preventDefault();e.stopPropagation()}},true);
deck.addEventListener('contextmenu',function(e){if(spOn||spT)e.preventDefault()});
deck.addEventListener('selectstart',function(e){if(spOn)e.preventDefault()});
/* 그림 위에서 길게 누른 채 움직여도 브라우저의 「그림 끌기」가 스포트라이트를 끄지 않게 */
deck.addEventListener('dragstart',function(e){e.preventDefault()});
var tsx=null;deck.addEventListener('touchstart',function(e){tsx=e.touches[0].clientX},{passive:true});
deck.addEventListener('touchend',function(e){if(tsx==null)return;var dx=e.changedTouches[0].clientX-tsx;tsx=null;if(Math.abs(dx)>50)(dx<0?fwd:back)()});
window.addEventListener('keydown',function(e){if(e.metaKey||e.ctrlKey||e.altKey)return;var k=e.key,tg=e.target;
  if(tg.closest&&tg.closest('input,textarea,select'))return;
  if((k===' '||k==='Enter')&&tg.closest&&tg.closest('a,button'))return;
  var hit=true;
  if(k==='ArrowRight'||k==='PageDown'||k===' '||k==='ArrowDown')fwd();
  else if(k==='ArrowLeft'||k==='PageUp'||k==='ArrowUp'||k==='Backspace')back();
  else if(k==='Home')go(0);else if(k==='End')go(N-1);
  else if(k==='n'||k==='N')tog('shownotes','bNotes');else if(k==='h'||k==='H')tog('clean');else if(k==='f'||k==='F')full();else if(k==='s'||k==='S')pOpen();else if(k==='Escape'&&document.body.classList.contains('presin'))pClose();
  else hit=false;
  if(hit){e.preventDefault();e.stopPropagation()}},true);
window.addEventListener('resize',fit);
window.addEventListener('hashchange',function(){var m=/^#s(\d+)$/.exec(location.hash);if(m)go(+m[1]-1)});
window.addEventListener('beforeprint',function(){S.forEach(function(s){mount(s,true)})});
window.addEventListener('afterprint',function(){S.forEach(function(s,i){if(i!==cur)unmount(s)})});
/* ---------- 발표자 모드 (S): 새 창에 지금 · 다음 슬라이드, 스크립트, 타이머 ---------- */
var SC=JSON.parse(document.getElementById('script-data').textContent),PW=null,PR=null,PT0=Date.now(),PTK=0,PFS=24;
try{PFS=+localStorage.getItem('suanPresFs')||24}catch(e){}
var PCSS='.pwrap{position:fixed;inset:0;display:flex;flex-direction:column;background:#0B1A3F;color:#E6ECFA;font-family:"Noto Sans KR",system-ui,sans-serif;z-index:300}'
+'.pwrap .ph{display:flex;align-items:center;gap:14px;padding:10px 18px;background:#071230;border-bottom:1px solid #1E2E5C;font-size:15px}'
+'.pwrap .pn{font:800 22px/1 "Noto Sans KR",system-ui,sans-serif;color:#BEF23C}.pwrap .pt{flex:1;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}'
+'.pwrap .tm{font:700 26px/1 "JetBrains Mono",Consolas,monospace;color:#FFD84D;min-width:96px;text-align:right}.pwrap .ck{font:500 15px/1 "JetBrains Mono",Consolas,monospace;color:#9FB0D8}'
+'.pwrap button{background:#16275A;color:#E6ECFA;border:1px solid #2B3F7A;border-radius:8px;padding:6px 12px;font:600 14px "Noto Sans KR";cursor:pointer}.pwrap button:hover{background:#21357A}'
+'.pwrap .pb{flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:16px;padding:16px}'
+'.pwrap .pl{display:grid;grid-template-rows:minmax(0,1.6fr) minmax(0,1fr);gap:12px;min-height:0}'
+'.pwrap .pc{display:flex;flex-direction:column;min-height:0}.pwrap .cap{font:700 13px "Noto Sans KR";letter-spacing:2px;color:#9FB0D8;margin:0 0 6px}'
+'.pwrap .box{position:relative;flex:1;min-height:0;overflow:hidden}.pwrap .deck.frame{position:absolute;inset:auto;left:0;top:0;width:1280px;height:720px;transform-origin:0 0;border-radius:6px;overflow:hidden;box-shadow:0 0 0 2px #2B3F7A}'
+'.pwrap .frame>section{position:absolute!important;top:0!important;left:0!important;transform:none!important;display:flex!important;box-shadow:none!important;border-radius:0!important}'
+'.pwrap .frame .an{animation:none!important;opacity:1!important;transform:none!important}.pwrap .frame .fig-host,.pwrap .frame .sv{visibility:visible}'
+'.pwrap .endbox{display:flex;align-items:center;justify-content:center;height:100%;border:2px dashed #2B3F7A;border-radius:6px;color:#9FB0D8;font-size:18px}'
+'.pwrap .sc{overflow:auto;background:#0F2150;border:1px solid #1E2E5C;border-radius:10px;padding:20px 26px;line-height:1.75}'
+'.pwrap .sc h3{margin:0 0 14px;font:800 1.05em "Noto Sans KR",system-ui,sans-serif;color:#BEF23C}.pwrap .sc p{margin:0 0 .9em}.pwrap .sc p.act{font-size:.78em;color:#0B1A3F;background:#FFD84D;border-radius:6px;padding:6px 12px;display:inline-block}'
+'.pwrap .sc code{font-family:"JetBrains Mono",Consolas,monospace;color:#CFE0FF;background:#1E2E5C;border-radius:4px;padding:0 5px;font-size:.92em}.pwrap .sc .nos{color:#9FB0D8;white-space:pre-wrap}';
function pEsc(t){return String(t).replace(/[&<>]/g,function(c){return{'&':'&amp;','<':'&lt;','>':'&gt;'}[c]})}
function pTpl(){return '<div class="pwrap"><div class="ph"><b class="pn"></b><span class="pt"></span><span class="tm">00:00</span><span class="ck"></span>'
 +'<button data-a="prev" title="←">◀</button><button data-a="next" title="→">▶</button><button data-a="fs-">가-</button><button data-a="fs+">가+</button><button data-a="reset">타이머 0</button><button data-a="close">닫기</button></div>'
 +'<div class="pb"><div class="pl"><div class="pc"><div class="cap">지금</div><div class="box" data-b="cur"></div></div><div class="pc"><div class="cap">다음</div><div class="box" data-b="nxt"></div></div></div>'
 +'<div class="sc" data-b="sc"></div></div></div>'}
function pShot(root,i,live){var box=root.querySelector('[data-b="'+(live?'cur':'nxt')+'"]');if(!box)return;box.innerHTML='';var d=box.ownerDocument;
  if(i>=N){box.innerHTML='<div class="endbox">마지막 슬라이드입니다</div>';return}
  var c=S[i].cloneNode(true);c.classList.add('active');
  if(live){var a=S[i].querySelectorAll('canvas'),b=c.querySelectorAll('canvas');for(var k=0;k<a.length&&k<b.length;k++){try{b[k].getContext('2d').drawImage(a[k],0,0)}catch(e){}}}
  var f=d.createElement('div');f.className='deck frame';f.appendChild(d.adoptNode?d.adoptNode(c):c);box.appendChild(f);
  var s=Math.min(box.clientWidth/1280,box.clientHeight/720)||.3;f.style.transform='scale('+s+')'}
function pScript(n){var x=SC[n];if(!x)return '<p class="nos">'+pEsc(NOTES[n]||'이 슬라이드에는 스크립트가 없습니다.')+'</p>';
  return '<h3>['+(n+1)+'] '+(x.title||'')+'</h3>'+x.a.map(function(t){return '<p class="act">'+t+'</p>'}).join('')+x.t.map(function(t){return '<p>'+t+'</p>'}).join('')}
function pUpd(){if(PW&&PW.closed){PW=null;PR=null}if(!PR)return;
  PR.querySelector('.pn').textContent=(cur+1)+' / '+N;PR.querySelector('.pt').textContent=S[cur].getAttribute('aria-label')||'';
  var sc=PR.querySelector('[data-b="sc"]');sc.style.fontSize=PFS+'px';sc.innerHTML=pScript(cur);sc.scrollTop=0;
  var w=PR.ownerDocument.defaultView;w.requestAnimationFrame(function(){pShot(PR,cur,true);pShot(PR,cur+1,false)});
  setTimeout(function(){if(PR)pShot(PR,cur,true)},900)}
function pTick(){if(!PR)return;var s=Math.floor((Date.now()-PT0)/1000),d=new Date();
  PR.querySelector('.tm').textContent=(s>=3600?Math.floor(s/3600)+':':'')+('0'+Math.floor(s%3600/60)).slice(-2)+':'+('0'+s%60).slice(-2);
  PR.querySelector('.ck').textContent=('0'+d.getHours()).slice(-2)+':'+('0'+d.getMinutes()).slice(-2)}
function pAct(a){if(a==='prev')back();else if(a==='next')fwd();else if(a==='reset'){PT0=Date.now();pTick()}
  else if(a==='fs+'||a==='fs-'){PFS=Math.max(14,Math.min(48,PFS+(a==='fs+'?2:-2)));try{localStorage.setItem('suanPresFs',PFS)}catch(e){}pUpd()}
  else if(a==='close')pClose()}
function pWire(root,win){root.addEventListener('click',function(e){var b=e.target.closest('button[data-a]');if(b)pAct(b.dataset.a)});
  if(win!==window){win.addEventListener('keydown',function(e){var k=e.key;if(e.metaKey||e.ctrlKey||e.altKey)return;
    if(k==='ArrowRight'||k==='PageDown'||k===' '||k==='ArrowDown')fwd();else if(k==='ArrowLeft'||k==='PageUp'||k==='ArrowUp')back();
    else if(k==='Home')go(0);else if(k==='End')go(N-1);else return;e.preventDefault()});
    win.addEventListener('resize',pUpd);win.addEventListener('beforeunload',function(){PW=null;PR=null})}}
function pClose(){if(PW){try{PW.close()}catch(e){}}PW=null;var o=document.getElementById('pres');if(o){o.remove();document.body.classList.remove('presin')}PR=null}
function pOpen(){if(PR){if(PW&&!PW.closed){PW.focus();return}pClose();return}
  var css=[].map.call(document.querySelectorAll('style'),function(x){return x.textContent}).join('\n');
  var lk=[].map.call(document.querySelectorAll('link[rel=stylesheet],link[rel=preconnect]'),function(x){return x.outerHTML}).join('');
  try{PW=window.open('','suanPresenter','width=1280,height=800');if(PW){var d=PW.document;d.open();
    d.write('<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>발표자 · '+pEsc(document.title)+'</title>'+lk+'<style>'+css+PCSS+'</style></head><body style="margin:0">'+pTpl()+'</body></html>');d.close();
    PR=d.querySelector('.pwrap');pWire(PR,PW)}}catch(e){PW=null;PR=null}
  if(!PR){/* 새 창을 열 수 없으면(팝업 차단 등) 이 화면 위에 띄웁니다. S로 닫습니다 */
    if(!document.getElementById('pcss')){var st=document.createElement('style');st.id='pcss';st.textContent=PCSS;document.head.appendChild(st)}
    var o=document.createElement('div');o.id='pres';o.innerHTML=pTpl();document.body.appendChild(o);document.body.classList.add('presin');PR=o.querySelector('.pwrap');pWire(PR,window)}
  clearInterval(PTK);PTK=setInterval(pTick,1000);pTick();pUpd()}
document.getElementById('bPres').onclick=pOpen;
window.SuanDeck={go:go,fwd:fwd,back:back,mountAll:function(){S.forEach(function(s){mount(s,true)})},get cur(){return cur},N:N};
fit();var m0=/^#s(\d+)$/.exec(location.hash);go(m0?+m0[1]-1:0);
if(document.fonts&&document.fonts.load)document.fonts.load('800 40px "Noto Sans KR"',JSON.stringify(CH)).then(function(){FV++},function(){});
})();
"""


@functools.lru_cache(maxsize=None)
@functools.lru_cache(maxsize=1)
def _sv():
    import importlib.util
    spec = importlib.util.spec_from_file_location("suanviz", ROOT / "suanviz.py")
    sv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sv)
    return sv


def slide_css() -> str:
    return _sv().slide_css(".deck>section") + ".deck>section.s-raw{padding:0}.deck>section.s-raw .ss{z-index:0;margin:0}"


def render(deck: Deck, ep: str, title: str, script: dict | None = None) -> str:
    secs = []
    for s in deck.slides:
        body = s["html"]
        if s["kind"] == "c":
            body = ('<div class="lbar"></div><div class="wm" aria-hidden="true">' + logo_svg()
                    + "SuanLab</div>" + body)
        secs.append(f'<section class="s-{s["kind"]}" data-ch="{s["ch"]}" aria-label="{html.escape(s["title"])}">{body}</section>')
    notes = json.dumps([s["notes"] for s in deck.slides], ensure_ascii=False).replace("</", "<\\/")
    script = script or {}
    sc = json.dumps([script.get(i + 1) for i in range(len(deck.slides))], ensure_ascii=False).replace("</", "<\\/")
    chs = json.dumps([html.escape(c) for c in deck.chapters], ensure_ascii=False).replace("</", "<\\/")
    full = f"{ep} {title}"
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(full)} · One-Shot Learning 2027</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;800;900&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
<style>{CSS}{slide_css()}</style>
</head>
<body>
<!-- ⓒ SuanLab · 이수안컴퓨터연구소. All Rights Reserved. -->
<div class="topbar">
  <a class="brand" href="https://suanlab.com" target="_blank" rel="noopener">{logo_svg()}<span class="t"><span class="sl">SuanLab</span> <i>·</i> <span class="k1">이수안</span><span class="k2">컴퓨터</span><span class="k3">연구소</span></span></a>
  <div class="tb-title">{html.escape(full)}</div>
  <div class="tb-nav">
    <span class="tb-stat" id="stat"></span>
    <button class="btn" id="bPrev" aria-label="이전">◀</button>
    <button class="btn" id="bNext" aria-label="다음">▶</button>
    <button class="btn" id="bNotes" title="N">노트</button>
    <button class="btn" id="bPres" title="S">발표자</button>
    <button class="btn" id="bFull" title="F">전체 화면</button>
  </div>
</div>
<div class="prog"><i id="bar"></i></div>
<main class="deck" id="deck">
{chr(10).join(secs)}
</main>
<div class="notes" id="notes" aria-live="polite"></div>
<div class="spot" id="spot" aria-hidden="true"></div>
<div class="help">← → 넘기기 · 길게 누르기 스포트라이트 · N 노트 · S 발표자 · H 바 숨기기 · F 전체 화면</div>
<script type="application/json" id="notes-data">{notes}</script>
<script type="application/json" id="script-data">{sc}</script>
<script type="application/json" id="chapters-data">{chs}</script>
<script>{JS}</script>
</body>
</html>
"""


def to_pdf(html_path: Path) -> Path:
    from playwright.sync_api import sync_playwright

    out = html_path.with_suffix(".pdf")
    with sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception:
            b = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1280, "height": 720})
        pg.goto(html_path.as_uri())
        pg.evaluate("SuanDeck.mountAll()")
        pg.wait_for_timeout(4500)
        pg.emulate_media(media="print", reduced_motion="reduce")
        pg.pdf(path=str(out), width="1280px", height="720px", print_background=True)
        b.close()
    return out


def build(nb_path: Path, out: Path, run: bool = True, pdf: bool = False) -> Path:
    nb = nbformat.read(nb_path, as_version=4)
    if run:
        print("노트북 실행 중 (그림과 코드 결과를 넣기 위해)…")
        execute(nb, nb_path)
    deck, ep, title = build_deck(nb)
    out.parent.mkdir(parents=True, exist_ok=True)
    script = load_script(nb_path.parent / "script.md")
    if script and max(script) != len(deck.slides):
        print(f"주의: 스크립트는 {max(script)}장, 덱은 {len(deck.slides)}장입니다. 번호가 맞는지 확인하세요.")
    out.write_text(inject_plotly(katexify(inline_images(render(deck, ep, title, script)))), encoding="utf-8")
    print(f"만들었습니다: {out} (슬라이드 {len(deck.slides)}장, {out.stat().st_size // 1024} KB)")
    if pdf:
        print(f"만들었습니다: {to_pdf(out)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", help="편 폴더 또는 노트북 경로")
    ap.add_argument("--pdf", action="store_true", help="인쇄용 PDF도 만듭니다 (playwright)")
    ap.add_argument("--no-exec", action="store_true", help="노트북을 실행하지 않고 저장된 출력을 씁니다")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()
    p = Path(a.episode).resolve()
    nb_path = p / "notebook.ipynb" if p.is_dir() else p
    folder = nb_path.parent
    out = Path(a.output) if a.output else folder / "slides" / f"{folder.name}.html"
    build(nb_path, out, run=not a.no_exec, pdf=a.pdf)


if __name__ == "__main__":
    main()
