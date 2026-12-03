"""강의 노트북으로 SuanLab 템플릿 슬라이드(.pptx) 초안을 만듭니다. PDF도 함께 만들 수 있습니다.

사용법:
    uv run scripts/make_slides.py episodes/01-computer-intro
    uv run scripts/make_slides.py episodes/01-computer-intro --pdf          # LibreOffice가 있으면 PDF도
    uv run scripts/make_slides.py episodes/01-computer-intro --template "D:/SuanLab Template v3.pptx"

템플릿 찾는 순서: --template → 환경 변수 SUANLAB_SLIDE_TEMPLATE → templates/slides/*.pptx
(템플릿 파일은 저장소에 올리지 않습니다. templates/slides/에 복사해 두세요.)

노트북에서 슬라이드로 옮기는 규칙
- 표지: 템플릿 1번 슬라이드에 편 제목과 「#NN · One-Shot Learning 2027 · 단계」
- 목차: 챕터 이름 (두 단)
- 이 강의에서 만들 것 · 학습 목표: 한 장
- 챕터(`## 제목` + `<!-- chapter -->`): 섹션 슬라이드, 「이 챕터의 핵심」 문장을 부제로
- `###` 소제목마다: 글머리표 슬라이드 (7줄이 넘으면 나눔), 표는 표 슬라이드
- 그림 셀(코드를 감춘 셀): 그림 슬라이드. 단계가 있는 그림은 마지막 단계의 모습을 넣고, 단계 설명은 발표자 노트로
- 코드 셀: 코드 슬라이드 (출력도 함께). 확인용 assert 셀은 넣지 않음
- 문단 설명과 「더 깊이」 안내는 발표자 노트로
- 정리 · 퀴즈 · 연습문제 · 다음 편 예고, 마지막에 템플릿의 채널 슬라이드
슬라이드는 초안입니다. PowerPoint에서 다듬어 쓰세요.
"""
import argparse
import base64
import copy
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import nbformat
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
NAVY, SKY, PURPLE, INK, GRAY = (RGBColor(0x00, 0x30, 0x96), RGBColor(0x42, 0x7E, 0xF0), RGBColor(0x6D, 0x31, 0x9E),
                                RGBColor(0x1A, 0x1F, 0x36), RGBColor(0x55, 0x5D, 0x70))
MAX_BULLETS, MAX_CHARS, MAX_CODE = 7, 420, 18

# 템플릿 레이아웃 이름 (SuanLab Template v3)
L_TOC, L_SECTION, L_CONTENT, L_TITLE_ONLY = "Two Content", "1_Section Header", "Title and Content", "Title Only"


# ---------------------------------------------------------------- 노트북 읽기

def md_inline(text: str):
    """**굵게**, `코드`, [링크](url)를 (글자, 굵게, 코드) 조각으로 나눕니다."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            out.append((part[2:-2], True, False))
        elif part.startswith("`"):
            out.append((part[1:-1], False, True))
        else:
            out.append((part, False, False))
    return out


def plain(text: str) -> str:
    return "".join(t for t, _, _ in md_inline(text)).strip()


def parse_md_block(src: str):
    """마크다운 덩어리 하나를 bullets(level, text) / table / notes로 나눕니다."""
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
            cur_table.append([plain(c) for c in cells])
            continue
        cur_table = None
        m = re.match(r"^(\s*)(?:[-*]|\d+\.)\s+(.*)", s)
        if m and not s.lstrip().startswith("<details"):
            level = min(2, len(m.group(1)) // 2)
            item = re.sub(r"<details>.*", "", m.group(2)).strip()
            if item and not re.fullmatch(r"\[[ x]\]\s*", item):
                bullets.append((level, re.sub(r"^\[[ x]\]\s*", "", item)))
            ans = re.search(r"<summary>.*?</summary>(.*?)</details>", s)
            if ans:
                notes.append("정답: " + plain(ans.group(1)))
            continue
        ans = re.search(r"<summary>.*?</summary>(.*?)</details>", s)
        if ans:
            notes.append("정답: " + plain(ans.group(1)))
            continue
        if s.startswith(">"):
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
    intro = {}
    items, in_ch = [], False
    for i, c in enumerate(cells):
        src = c.source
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
                items.append(dict(kind="section" if "<!-- chapter" in src else "heading", title=title,
                                  sub=plain(core.group(1)) if core else ""))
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
            if c.metadata.get("cellView") == "form" or "hide-input" in c.metadata.get("tags", []):
                t = re.sub(r"\{.*\}", "", src.split("\n", 1)[0].replace("#@title", "")).strip()
                items.append(dict(kind="figure", title=re.sub(r"^그림:\s*", "", t) or "그림", cell=i))
            elif sum(l.strip().startswith("assert") for l in src.splitlines()) >= 1 and len(src.splitlines()) <= 14:
                continue                    # 「확인해 보기」 검증 셀은 슬라이드에 넣지 않습니다
            elif src.strip() and not src.strip().startswith("# 실습 프로젝트 코드") and not src.strip().startswith("# AI가 만든 코드"):
                items.append(dict(kind="code", cell=i, src=src))
    return head, stage, intro, items


# ---------------------------------------------------------------- 실행과 그림 캡처

def execute(nb, path: Path):
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=900, kernel_name="python3", allow_errors=True,
                   resources={"metadata": {"path": str(path.parent)}}).execute()


def capture_figures(nb, cells, workdir: Path) -> dict:
    """그림 셀의 출력을 PNG로 만듭니다. 단계가 있는 그림은 마지막 단계까지 넘긴 모습을 찍습니다."""
    out, todo = {}, []
    for i in cells:
        outs = nb.cells[i].get("outputs", [])
        html = next((o["data"]["text/html"] for o in outs if "text/html" in o.get("data", {})), None)
        png = next((o["data"]["image/png"] for o in outs if "image/png" in o.get("data", {})), None)
        if html:
            todo.append((i, html))
        elif png:
            p = workdir / f"fig{i}.png"
            p.write_bytes(base64.b64decode(png))
            out[i] = (p, "")
    if not todo:
        return out
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception:
            b = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=2)
        for i, html in todo:
            stepper = 'class="btn ghost toggle"' in html
            if stepper:
                html = html.replace('"autoplay": true', '"autoplay": false').replace('"repeat": true', '"repeat": false')
            pg.set_content('<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#fff}'
                           '.sv .bar.needjs,.sv .bar .hint{display:none!important}</style>'
                           f'<div id="shot" style="width:1040px;padding:10px">{html}</div>')
            pg.wait_for_timeout(500)
            notes = ""
            if stepper:
                pg.focus(".sv")
                for _ in range(60):
                    pg.keyboard.press("ArrowRight")
                pg.wait_for_timeout(900)
                notes = pg.evaluate("[...document.querySelectorAll('.sv .fb li')].map(l=>l.innerText).join('\\n')")
            else:
                pg.evaluate("""()=>{document.querySelectorAll('button').forEach(b=>{const t=(b.getAttribute('title')||'')
                  +(b.getAttribute('onclick')||'');if(/play_animation/.test(t)&&!/reverse/i.test(t))b.click();});}""")
                pg.wait_for_timeout(3500)
            p = workdir / f"fig{i}.png"
            pg.locator("#shot").screenshot(path=str(p))
            trim(p)
            out[i] = (p, notes)
        b.close()
    return out


def trim(path: Path, margin: int = 20) -> None:
    """그림 둘레의 흰 여백을 잘라 슬라이드에 크게 들어가게 합니다."""
    from PIL import Image, ImageChops

    im = Image.open(path).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).point(lambda v: 255 if v > 6 else 0).getbbox()
    if box:
        l, t, r, b = box
        im.crop((max(0, l - margin), max(0, t - margin), min(im.width, r + margin), min(im.height, b + margin))).save(path)


def code_output(cell, limit=8) -> str:
    texts = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            texts.append(o.get("text", ""))
        elif "text/plain" in o.get("data", {}) and "text/html" not in o.get("data", {}):
            texts.append(o["data"]["text/plain"])
        elif o.get("output_type") == "error":
            texts.append(f'{o.get("ename")}: {o.get("evalue")}')
    lines = "".join(texts).rstrip("\n").split("\n") if texts else []
    return "\n".join(lines[:limit] + (["…"] if len(lines) > limit else []))


# ---------------------------------------------------------------- 슬라이드 만들기

class Deck:
    def __init__(self, template: Path, footer: str):
        self.prs = Presentation(str(template))
        self.footer = footer
        self.layout = {l.name: l for l in self.prs.slide_layouts}
        for name in (L_TOC, L_SECTION, L_CONTENT, L_TITLE_ONLY):
            if name not in self.layout:
                raise SystemExit(f"템플릿에 「{name}」 레이아웃이 없습니다. SuanLab Template v3를 쓰세요")
        slides = list(self.prs.slides)
        self.cover, self.end = slides[0], slides[-1]
        for s in slides[1:-1]:
            self._drop(s)
        # 새 슬라이드와 파일 이름이 겹치지 않도록 남긴 두 장의 이름을 잠시 바꿉니다
        from pptx.opc.packuri import PackURI
        self.cover.part.partname = PackURI("/ppt/slides/slide9001.xml")
        self.end.part.partname = PackURI("/ppt/slides/slide9002.xml")

    def _drop(self, slide):
        lst = self.prs.slides._sldIdLst
        for sid in list(lst):
            if self.prs.part.related_part(sid.rId) is slide.part:
                self.prs.part.drop_rel(sid.rId)
                lst.remove(sid)

    def finish(self, path: Path):
        lst = self.prs.slides._sldIdLst
        ids = list(lst)
        end_id = next(sid for sid in ids if self.prs.part.related_part(sid.rId) is self.end.part)
        lst.remove(end_id)
        lst.append(end_id)
        from pptx.opc.packuri import PackURI
        parts = [self.prs.part.related_part(sid.rId) for sid in lst]
        for k, part in enumerate(parts, 1):           # 순서대로 slide1.xml, slide2.xml … 로 정리
            part.partname = PackURI(f"/ppt/slides/tmp{k}.xml")
        for k, part in enumerate(parts, 1):
            part.partname = PackURI(f"/ppt/slides/slide{k}.xml")
        self.prs.save(str(path))

    def _slide(self, layout, title=None):
        s = self.prs.slides.add_slide(self.layout[layout])
        for ph in self.layout[layout].placeholders:
            if ph.placeholder_format.idx in (11, 12):
                el = copy.deepcopy(ph._element)
                s.shapes._spTree.append(el)
        for ph in s.placeholders:
            if ph.placeholder_format.idx == 11:
                ph.text_frame.text = self.footer
        if title is not None and s.shapes.title is not None:
            s.shapes.title.text_frame.text = title
        return s

    @staticmethod
    def notes(s, text):
        text = "\n".join(t for t in text if t) if isinstance(text, (list, tuple)) else text
        if text:
            s.notes_slide.notes_text_frame.text = text

    @staticmethod
    def _runs(p, text, size=None, color=None):
        for t, bold, code in md_inline(text):
            r = p.add_run()
            r.text = t
            if bold:
                r.font.bold = True
            if code:
                r.font.name = "Consolas"
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = color

    def cover_slide(self, title, sub):
        tf = self.cover.shapes.title.text_frame
        runs = tf.paragraphs[0].runs
        runs[0].text = title
        runs[-1].text = sub
        if len(sub) > 26:
            runs[-1].font.size = Pt(28)
        for r in runs[1:-1]:
            r.text = ""

    def toc(self, chapters):
        s = self._slide(L_TOC, "목차")
        cols = [p for p in s.placeholders if p.placeholder_format.idx in (1, 2)]
        half = (len(chapters) + 1) // 2
        for k, (ph, part) in enumerate(zip(cols, (chapters[:half], chapters[half:]))):
            tf = ph.text_frame
            tf.clear()
            for j, name in enumerate(part):
                p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                pPr = p._p.get_or_add_pPr()
                pPr.set("marL", "457200")
                pPr.set("indent", "-457200")
                bu = pPr.makeelement(qn("a:buAutoNum"), {"type": "arabicPeriod", "startAt": str(k * half + 1)})
                pPr.append(bu)
                self._runs(p, name)

    def section(self, title, sub=""):
        s = self._slide(L_SECTION, title)
        for ph in s.placeholders:
            if ph.placeholder_format.idx == 1:
                ph.text_frame.text = sub
        return s

    def bullets(self, title, items, notes=()):
        chunks, cur, n = [], [], 0
        for it in items:
            if cur and (len(cur) >= MAX_BULLETS or n + len(it[1]) > MAX_CHARS):
                chunks.append(cur)
                cur, n = [], 0
            cur.append(it)
            n += len(it[1])
        if cur:
            chunks.append(cur)
        for k, chunk in enumerate(chunks):
            s = self._slide(L_CONTENT, title + (f" ({k + 1}/{len(chunks)})" if len(chunks) > 1 else ""))
            body = next(p for p in s.placeholders if p.placeholder_format.idx == 1)
            tf = body.text_frame
            tf.clear()
            for j, (lvl, text) in enumerate(chunk):
                p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                p.level = lvl
                self._runs(p, text)
            self.notes(s, notes if k == 0 else ())

    def table(self, title, rows, notes=()):
        rows = [r for r in rows if any(r)]
        if not rows:
            return
        s = self._slide(L_TITLE_ONLY, title)
        ncol = max(len(r) for r in rows)
        nrow = min(len(rows), 12)
        h = min(Inches(0.5) * nrow, Inches(5.8))
        shape = s.shapes.add_table(nrow, ncol, Inches(0.6), Inches(1.15), Inches(12.1), h)
        tbl = shape.table
        for i, r in enumerate(rows[:nrow]):
            for j in range(ncol):
                cell = tbl.cell(i, j)
                cell.text = ""
                p = cell.text_frame.paragraphs[0]
                self._runs(p, r[j] if j < len(r) else "", size=14, color=RGBColor(255, 255, 255) if i == 0 else INK)
                if i == 0:
                    p.runs and setattr(p.runs[0].font, "bold", True)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = NAVY
                else:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i % 2 else RGBColor(0xEE, 0xF4, 0xFE)
        self.notes(s, notes)

    def figure(self, title, png: Path, notes=""):
        from PIL import Image

        s = self._slide(L_TITLE_ONLY, title)
        im = Image.open(png)
        box_x, box_y, box_w, box_h = Inches(0.6), Inches(1.05), Inches(12.1), Inches(5.85)
        scale = min(box_w / im.width, box_h / im.height)
        w, h = int(im.width * scale), int(im.height * scale)
        s.shapes.add_picture(str(png), box_x + (box_w - w) // 2, box_y + (box_h - h) // 2, w, h)
        self.notes(s, notes)

    def code(self, title, src, output="", notes=()):
        s = self._slide(L_TITLE_ONLY, title)
        lines = src.rstrip("\n").split("\n")
        if lines and lines[0].startswith("#") and title.startswith("코드: ") and lines[0].lstrip("# ").strip()[:40] == title[4:]:
            lines = lines[1:]
            while lines and not lines[0].strip():
                lines = lines[1:]
        shown = lines[:MAX_CODE] + (["# …"] if len(lines) > MAX_CODE else [])
        out_lines = output.split("\n") if output else []
        code_h = Inches(min(5.6 if not out_lines else 4.0, 0.3 * len(shown) + 0.4))
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(1.1), Inches(12.1), code_h)
        box.adjustments[0] = 0.04
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0xF4, 0xF7, 0xFD)
        box.line.color.rgb = RGBColor(0xCF, 0xDD, 0xFB)
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.25)
        for j, line in enumerate(shown):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = line or " "
            r.font.name = "Consolas"
            r.font.size = Pt(15 if len(shown) <= 12 else 13)
            r.font.color.rgb = NAVY if not line.lstrip().startswith("#") else GRAY
        tf.vertical_anchor = MSO_ANCHOR.TOP
        if out_lines:
            top = Inches(1.1) + code_h + Inches(0.2)
            ob = s.shapes.add_textbox(Inches(0.6), top, Inches(12.1), Inches(6.9) - top)
            otf = ob.text_frame
            otf.word_wrap = True
            p = otf.paragraphs[0]
            r = p.add_run()
            r.text = "실행 결과"
            r.font.bold = True
            r.font.size = Pt(13)
            r.font.color.rgb = PURPLE
            for line in out_lines:
                p = otf.add_paragraph()
                r = p.add_run()
                r.text = line or " "
                r.font.name = "Consolas"
                r.font.size = Pt(13)
                r.font.color.rgb = INK
        self.notes(s, list(notes) + ["코드:\n" + src])


def find_template(arg: str | None) -> Path:
    cands = [arg, os.environ.get("SUANLAB_SLIDE_TEMPLATE")] + sorted(map(str, (ROOT / "templates" / "slides").glob("*.pptx")))
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    raise SystemExit("슬라이드 템플릿을 찾지 못했습니다. SuanLab Template v3.pptx를 templates/slides/에 복사하거나 "
                     "--template로 경로를 알려 주세요")


def code_title(src: str, fallback: str) -> str:
    first = src.strip().split("\n", 1)[0]
    if first.startswith("#"):
        return "코드: " + first.lstrip("# ").strip()[:40]
    return f"코드: {fallback}"


def build(nb_path: Path, template: Path, out: Path, pdf: bool) -> Path:
    nb = nbformat.read(nb_path, as_version=4)
    head, stage, intro, items = chapter_items(nb)
    ep, title = (head.split(" ", 1) + [""])[:2]
    print("노트북 실행 중 (그림과 코드 결과를 넣기 위해)…")
    execute(nb, nb_path)
    with tempfile.TemporaryDirectory() as tmp:
        figs = capture_figures(nb, [it["cell"] for it in items if it["kind"] == "figure"], Path(tmp))
        deck = Deck(template, f"{title}  -  {ep}  ·  One-Shot Learning 2027")
        deck.cover_slide(title, f"{ep} · One-Shot Learning 2027" + (f" · {stage}" if stage else ""))
        deck.toc([it["title"] for it in items if it["kind"] == "section"])
        if intro:
            b = []
            for key in ("이 강의에서 만들 것", "학습 목표"):
                if key in intro:
                    b.append((0, f"**{key}**"))
                    b += [(1, t) for _, t in intro[key][0]]
            deck.bullets("이 강의에서 만들 것과 학습 목표", b)
        last_title, pending = "", []
        for n_it, it in enumerate(items):
            k = it["kind"]
            if k == "section":
                deck.section(it["title"], it["sub"])
                last_title = it["title"]
            elif k == "heading":
                last_title = it["title"]
            elif k == "md":
                bullets, tables, notes = parse_md_block(it["src"])
                t = it["title"] or last_title
                if bullets:
                    deck.bullets(t, bullets, notes)
                    notes = []
                for tb in tables:
                    deck.table(t, tb, notes)
                    notes = []
                if not bullets and not tables and notes:
                    nxt = items[n_it + 1]["kind"] if n_it + 1 < len(items) else ""
                    short = [n for n in notes if len(n) < 160][:5]
                    if nxt in ("figure", "code"):
                        pending = notes          # 그림·코드 앞의 안내 문장은 그 슬라이드의 노트로
                    elif short and it["title"] != last_title:
                        deck.bullets(t, [(0, n) for n in short], notes)
            elif k == "figure" and it["cell"] in figs:
                png, fnotes = figs[it["cell"]]
                deck.figure(it["title"], png, pending + ([fnotes] if fnotes else []))
                pending = []
            elif k == "code":
                deck.code(code_title(it["src"], last_title), it["src"], code_output(nb.cells[it["cell"]]), pending)
                pending = []
        out.parent.mkdir(parents=True, exist_ok=True)
        deck.finish(out)
    n = len(Presentation(str(out)).slides)
    print(f"만들었습니다: {out} (슬라이드 {n}장)")
    if pdf:
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if not soffice:
            print("LibreOffice가 없어 PDF는 만들지 않았습니다. PowerPoint에서 「PDF로 내보내기」를 쓰세요")
        else:
            subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out.parent), str(out)],
                           check=True, stdout=subprocess.DEVNULL, timeout=600)
            print(f"만들었습니다: {out.with_suffix('.pdf')}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", help="편 폴더 또는 노트북 경로")
    ap.add_argument("--template")
    ap.add_argument("--pdf", action="store_true", help="PDF도 만듭니다 (LibreOffice 필요)")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()
    p = Path(a.episode).resolve()
    nb_path = p / "notebook.ipynb" if p.is_dir() else p
    folder = nb_path.parent
    out = Path(a.output) if a.output else folder / "slides" / f"{folder.name}.pptx"
    build(nb_path, find_template(a.template), out, a.pdf)


if __name__ == "__main__":
    main()
