"""suanviz 부품 검사: HTML이 안전하게 만들어지는지, 브라우저에서 오류 없이 그려지는지 확인합니다.

    uv run pytest tests            # 전체
    uv run pytest tests -k "not browser"   # 브라우저 없이 빠르게
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import suanviz as sv  # noqa: E402

TRICKY = 'a < b & "c" </script><!-- <b>굵게</b>'


def all_components():
    return {
        "title": sv.title_card("01", TRICKY, stage="1단계", chapters=[TRICKY, "정리"]),
        "logo": sv.logo(80),
        "timeline": sv.timeline([(str(1900 + i * 10), f"사건 이름이 조금 긴 편 {i}", TRICKY) for i in range(12)]),
        "loop": sv.agent_loop(),
        "pipeline": sv.pipeline([dict(title=TRICKY, sub=TRICKY, desc=TRICKY), dict(t="예전 키", s="부제", p="설명")] * 3),
        "stack": sv.stack([dict(title="파이썬", code="c = a + b", desc=TRICKY), dict(t="기계어", code="8B 45 F8", via="어셈블러")]),
        "sequence": sv.mcp_a2a(),
        "bars": sv.bars([dict(title="A", value=1, value_text="1"), dict(t="B", v=1e6, vt="100만", note=TRICKY)], log=True),
        "cards": sv.cards([dict(title="CPU", value="전문가", desc=TRICKY), dict(k="GPU", v="계산원", n="예전 키")]),
        "hash": sv.hash_compare(["suanlab", "suanlab!", "suanlab"]),
        "trace": sv.trace("total = 0\nfor i in range(3):\n    total += i\n    print(i, '" + TRICKY.replace("'", "") + "')\n"),
        "sort": sv.sort_demo([5, 2, 9, 1, 6], "insertion"),
        "search": sv.search_demo([1, 3, 5, 7, 9, 11], 9),
        "matmul": sv.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
        "heatmap": sv.heatmap([[0.7, 0.3], [0.2, 0.8]], rows=[TRICKY, "b"], cols=["x", "y"]),
        "bfs": sv.bfs(list("ABCDEF"), [("A", "B"), ("A", "C"), ("B", "D"), ("C", "E"), ("E", "F")], "A", layout="tree", root="A"),
        "graph": sv.graph(["서울", "대전", "부산"], [("서울", "대전", 140), ("대전", "부산", 200)], directed=True),
        "graph_steps": sv.graph([1, 2, 3], [(1, 2), (1, 3)], [dict(hide=[3]), dict(labels={1: TRICKY[:3]})], layout="tree", root=1),
        "hashtable": sv.hashtable([(TRICKY, 1), ("배", 2), ("귤", 3)], size=3, find=["배", "없음"]),
        "linked": sv.linked(["A", TRICKY[:4], "C"], [("insert_after", "A", "X"), ("remove", "C"), ("reverse",)]),
        "dptable": sv.dptable(["", TRICKY[:3]], ["a", "b"], [dict(cell=(1, 1), value=2, **{"from": [(0, 1)]}, formula=TRICKY, title=TRICKY)],
                              init=[(0, 0, 0), (0, 1, 1)], blocked=[(1, 0)]),
        "gantt": sv.gantt([(TRICKY[:3], 0, 3), ("B", 1, 2)], [(TRICKY[:3], 0, 3), (None, 3, 4), ("B", 4, 6)], notes={1: TRICKY}),
        "cpu": sv.cpu([(0, TRICKY, "0001"), (1, "HALT")], [dict(pc=0, phase="fetch", ir=TRICKY, reg=[1, 2, 3, 4], mem=[5], changed=["R0", "M0", "PC"], title=TRICKY, desc=TRICKY),
                                                          dict(pc=1, reg=[0, 0, 0, 0], out=[TRICKY])], show_bits=True),
        "encap": sv.encap([dict(name=TRICKY, proto=TRICKY), dict(name="전송", hdr=TRICKY, hdr_sub=TRICKY), dict(name="링크", hdr="MAC", trailer=TRICKY),
                           dict(name="물리")], TRICKY),
        "btree": sv.btree(list(range(3, 60, 2)), [21, 22], title=TRICKY),
        "web": sv.web("<p>" + TRICKY + "</p>", "p{color:red}", "console.log('" + "x" + "')", console=True,
                      steps=[dict(css="p{color:blue}", title=TRICKY, desc=TRICKY, hl=TRICKY)]),
        "testrun": sv.testrun([TRICKY, "b"], [dict(code=TRICKY + "⟦x⟧", status={TRICKY: "fail"}, phase="red", title=TRICKY, desc=TRICKY),
                                              dict(code="y", status={TRICKY: "pass", "b": "pass"}, phase="green")]),
        "sort_merge": sv.sort_demo([5, 2, 8, 1, 9], "merge"),
        "sort_quick": sv.sort_demo([5, 2, 8, 1, 9], "quick"),
        "network": sv.network([4, 6, 3]),
        "tokens": sv.tokens(["안녕", "하세요", TRICKY], [1, 2, 3], text="안녕하세요"),
        "attention": sv.attention(["나는", "밥을", "먹었다"], [[.6, .2, .2], [.1, .7, .2], [.3, .3, .4]]),
        "quiz": sv.quiz([dict(q=TRICKY, choices=["가", "나"], answer=1, explain=TRICKY)]),
        "compare": sv.compare([("방식", TRICKY, "동시에")], left="CPU", right="GPU"),
        "slides": sv.slides([sv.chapter(1, TRICKY, TRICKY),
                             dict(title=TRICKY, points=[TRICKY, (TRICKY, "보충")], table=[["가", "나"], [TRICKY, "x"]]),
                             dict(title="카드", cards=[("CPU", "전문가", TRICKY), ("GPU", "계산원", "")]),
                             dict(title="비교", columns=[("왼쪽", [TRICKY]), ("오른쪽", ["b"])], callout=TRICKY),
                             dict(title="숫자", points=["a"], big=("256", "가지", TRICKY)), dict(quote=TRICKY, by="누구")]),
    }


def script_of(h):
    return re.search(r"<script>(.*)</script>", h.data, re.S).group(1)


def test_script_cannot_be_closed_by_data():
    for name, h in all_components().items():
        low = h.data.lower()
        # 데이터가 </script를 끼워 넣으면 여는 태그보다 닫는 태그가 많아집니다 (표지는 표지 + 「이번 편의 자리」 두 덩어리)
        assert low.count("</script") == low.count("<script"), name
        for js in re.findall(r"<script>(.*?)</script>", h.data, re.S):
            assert "<!--" not in js, name


def test_text_is_escaped_in_html():
    h = sv.title_card("01", TRICKY).data
    assert "<b>굵게</b>" not in h.split("<script>")[0]
    assert "&lt;/script&gt;" in h


def test_old_and_new_keys_both_work():
    a = sv.pipeline([dict(t="가", s="나", p="다")]).data
    b = sv.pipeline([dict(title="가", sub="나", desc="다")]).data
    strip = lambda s: re.sub(r"sv-pipe-[0-9a-f]{8}", "X", s)
    assert strip(a) == strip(b)


def test_config_changes_defaults():
    try:
        sv.config(autoplay=False, scale=1.3)
        h = sv.pipeline([dict(title="하나")]).data
        assert '"autoplay": false' in h and "zoom:1.3" in h
        assert '"autoplay": true' in sv.pipeline([dict(title="하나")], autoplay=True).data
    finally:
        sv.config(autoplay=True, scale=1.0)


def test_unique_ids():
    ids = {re.search(r'id="(sv-[^"]+)"', sv.logo().data).group(1) for _ in range(50)}
    assert len(ids) == 50


# ---------------------------------------------------------------- 브라우저 검사

playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=["--no-sandbox"])
        except Exception:  # 로컬에 크롬만 있을 때
            b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        yield b
        b.close()


def page_for(browser, html, width=1000, js=True):
    ctx = browser.new_context(viewport={"width": width + 40, "height": 800}, java_script_enabled=js)
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.set_content(f'<!doctype html><meta charset="utf-8"><body style="margin:8px;width:{width}px">{html}</body>')
    pg.wait_for_timeout(900)
    return pg, errors


@pytest.mark.parametrize("name", list(all_components()))
@pytest.mark.parametrize("width", [1000, 600])
def test_browser_renders_without_errors(browser, name, width):
    pg, errors = page_for(browser, all_components()[name].data, width)
    assert errors == [], errors
    # 그림이 상자 밖으로 넘치지 않아야 합니다
    over = pg.evaluate("""()=>{const r=document.querySelector('.sv');return r.scrollWidth-r.clientWidth}""")
    assert over <= 2, f"{name}: 가로로 {over}px 넘침"


def test_browser_timeline_labels_inside(browser):
    pg, _ = page_for(browser, all_components()["timeline"].data, 1000)
    bad = pg.evaluate("""()=>{const s=document.querySelector('.stage svg').getBoundingClientRect();
      return [...document.querySelectorAll('.ev text')].filter(t=>{const b=t.getBoundingClientRect();
        return b.left<s.left-1||b.right>s.right+1}).length}""")
    assert bad == 0


def test_trace_records_lines_and_values():
    h = sv.trace("x = 1\nx = x + 41\nprint(x)").data
    assert '"x", "42"' in h and "42\\n" in h


def test_trace_function_and_errors():
    src = "def f(n):\n    s = 0\n    for i in range(n):\n        s += i\n    return s\n"
    ns = {}
    exec(compile(src, "<f>", "exec"), ns)
    with pytest.raises(ValueError):
        sv.trace(ns["f"], 3)            # 소스를 찾을 수 없는 함수는 친절한 오류
    assert "ZeroDivisionError" in sv.trace("a = 1\nb = a / 0").data


def test_sort_demo_ends_sorted():
    for algo in ("bubble", "selection", "insertion"):
        frames = sv._sort_frames([5, 2, 9, 1, 6, 3], algo)
        assert frames[-1]["values"] == [1, 2, 3, 5, 6, 9], algo


def test_matmul_result():
    assert '"C": [["19", "22"], ["43", "50"]]' in sv.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]).data
    with pytest.raises(ValueError):
        sv.matmul([[1, 2]], [[1, 2]])


def test_youtube_meta(tmp_path):
    import subprocess
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "y.md"
    subprocess.run([sys.executable, str(root / "scripts/youtube_meta.py"), str(root / "episodes/01-computer-intro"),
                    "-o", str(out)], check=True)
    text = out.read_text(encoding="utf-8")
    assert "0:00 오프닝" in text and "#한번에끝내기" in text and "을(를)" not in text


@pytest.mark.parametrize("name", ["title", "pipeline", "bars", "cards", "hash", "quiz", "compare", "tokens"])
def test_browser_without_javascript_still_shows_text(browser, name):
    pg, _ = page_for(browser, all_components()[name].data, js=False)
    text = pg.evaluate("document.body.innerText")
    assert len(text.strip()) > 5, name


def test_browser_timers_stop_when_removed(browser):
    pg, _ = page_for(browser, all_components()["title"].data + all_components()["sequence"].data)
    n = pg.evaluate("""async()=>{document.querySelectorAll('.sv').forEach(e=>e.remove());
      await new Promise(r=>setTimeout(r,400));let c=0;const o=window.setTimeout;window.setTimeout=(f,t)=>{c++;return o(f,t)};
      await new Promise(r=>o(r,3000));return c}""")
    assert n == 0


def test_browser_quiz_scores(browser):
    pg, _ = page_for(browser, sv.quiz([dict(q="1+1?", choices=["1", "2"], answer=1)]).data)
    pg.click(".ch button >> nth=1")
    assert "정답 1개" in pg.inner_text(".score")


def test_thumbnail_tool(tmp_path):
    import subprocess
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "t.png"
    subprocess.run([sys.executable, str(root / "scripts/make_thumbnail.py"), "01", "컴퓨터 개론 한번에 끝내기",
                    "--hook", "0과 1에서 ChatGPT까지", "-o", str(out)], check=True)
    assert out.stat().st_size > 20000


def test_browser_keyboard_steps(browser):
    pg, _ = page_for(browser, sv.pipeline([dict(title=str(i)) for i in range(5)], autoplay=False).data)
    pg.focus(".sv")                         # 그림에 초점을 준 뒤 키로 넘김 (정거장을 누르면 그 단계로 건너뛰므로 누르지 않음)
    pg.keyboard.press("ArrowRight")
    pg.keyboard.press("ArrowRight")
    assert pg.text_content(".caption").startswith("3.")
    pg.keyboard.press("ArrowLeft")
    assert pg.text_content(".caption").startswith("2.")


def test_slides_in_cell(browser):
    """셀 안 슬라이드: → 는 그림 단계를 먼저 넘기고, 노트와 슬라이드 정의(JSON)가 함께 들어갑니다."""
    h = sv.slides([sv.chapter(2, "정보의 표현", "핵심 문장", note="표지 노트"),
                   dict(title="세 단계", figure=sv.pipeline([dict(title=t) for t in "가나다"]), note="그림 노트"),
                   dict(title="끝", points=["**굵게**"])]).data
    spec = json.loads(re.search(r'class="sv-slides-spec">(.*?)</script>', h, re.S).group(1))
    assert [x["kind"] for x in spec] == ["chapter", "slide", "slide"] and spec[1]["note"] == "그림 노트"
    pg, errors = page_for(browser, h)
    pg.click(".s-stage")
    assert pg.inner_text(".cnt") == "1 / 3"
    pg.keyboard.press("ArrowRight")
    pg.wait_for_timeout(300)
    assert pg.inner_text(".cnt") == "2 / 3"
    assert pg.evaluate("document.querySelector('.s-fh .sv')._svStep.cur") == 0
    pg.keyboard.press("ArrowRight")
    pg.keyboard.press("ArrowRight")
    assert pg.inner_text(".cnt") == "2 / 3"      # 그림의 단계가 먼저 넘어갑니다
    assert pg.evaluate("document.querySelector('.s-fh .sv')._svStep.cur") == 2
    pg.keyboard.press("ArrowRight")
    assert pg.inner_text(".cnt") == "3 / 3" and pg.locator(".s-fh .sv").count() == 0   # 나가면 그림을 뗍니다
    pg.click(".snote")
    assert pg.is_visible(".s-notes")
    assert not errors
    pg, _ = page_for(browser, h, js=False)         # 자바스크립트가 없으면 모든 장을 차례로 보여 줍니다
    assert pg.locator(".ss").count() == 3 and pg.is_visible("text=끝")


def test_single_slide(browser):
    """한 장짜리 sv.slide: 버튼 없이, 슬라이드를 누르면 그림의 다음 단계 (Colab 슬라이드쇼용)."""
    h = sv.slide(title="세 단계", points=["설명"], figure=sv.pipeline([dict(title=t) for t in "가나다"]), note="노트").data
    assert "sprev" not in h.split("<script>")[0] and 'class="sv single stepfig"' in h
    spec = json.loads(re.search(r'class="sv-slides-spec">(.*?)</script>', h, re.S).group(1))
    assert len(spec) == 1 and spec[0]["note"] == "노트"
    pg, errors = page_for(browser, h)
    pg.wait_for_timeout(300)
    assert pg.evaluate("document.querySelector('.s-fh .sv')._svStep.cur") == 0
    for _ in range(2):                             # 그림 밖(제목 쪽) 빈 곳을 누릅니다
        pg.click(".s-stage", position={"x": 30, "y": 20})
        pg.wait_for_timeout(50)
    assert pg.evaluate("document.querySelector('.s-fh .sv')._svStep.cur") == 2
    pg.click(".s-stage", position={"x": 30, "y": 20})    # 마지막 다음은 처음 단계로
    pg.wait_for_timeout(50)
    assert pg.evaluate("document.querySelector('.s-fh .sv')._svStep.cur") == 0
    assert pg.locator(".s-fh .bar").first.is_hidden() and not errors
    assert sv.slide(sv.chapter(1, "제목", "핵심")).data.count('class="ss s-chap') == 1


def test_block_natural_height(browser):
    """sv.block: 16:9 틀 없이 내용만큼의 높이, 글자는 폭을 따라 커지고, 덱용 정의는 슬라이드 한 장."""
    h = sv.block(title="요점", points=["**하나**", "둘"], note="노트").data
    spec = json.loads(re.search(r'class="sv-slides-spec">(.*?)</script>', h, re.S).group(1))
    assert len(spec) == 1 and "s-lb" in spec[0]["html"] and spec[0]["note"] == "노트"
    sizes = []
    for w in (700, 1500):
        pg = browser.new_page(viewport={"width": w + 40, "height": 900})
        pg.set_content(f"<div style='width:{w}px'>{h}</div>")
        pg.wait_for_timeout(200)
        box = pg.locator(".ss.blk").bounding_box()
        assert box["height"] < box["width"] * 9 / 16 * .8          # 16:9보다 훨씬 낮음
        sizes.append(pg.evaluate("parseFloat(getComputedStyle(document.querySelector('.s-pts li')).fontSize)"))
        pg.close()
    assert sizes[1] > sizes[0] * 1.3
    hf = sv.block(title="단계", figure=sv.pipeline([dict(title=t) for t in "가나다"])).data
    pg, errors = page_for(browser, hf)
    pg.click(".s-fig", position={"x": 8, "y": 8})
    pg.wait_for_timeout(50)
    assert pg.evaluate("document.querySelector('.s-fh .sv')._svStep.cur") == 1 and not errors


def _slides_notebook(path):
    """그림 셀(저장된 출력)과 코드 셀이 있는 작은 강의 노트북."""
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output
    fig = new_code_cell('#@title 그림: 세 단계 { display-mode: "form" }\nsv.pipeline(...)',
                        metadata={"cellView": "form", "tags": ["hide-input"]},
                        outputs=[new_output("display_data", data={"text/html": sv.pipeline(
                            [dict(title=t, desc=f"{t} 설명") for t in ("입력", "처리", "출력")]).data})])
    code = new_code_cell("# 더하기\nprint(1 + 2)", outputs=[new_output("stream", name="stdout", text="3\n")])
    deck = new_code_cell('#@title 슬라이드 { display-mode: "form" }\nsv.slides([...])',
                         metadata={"cellView": "form", "tags": ["hide-input"]},
                         outputs=[new_output("display_data", data={"text/html": sv.slides([
                             sv.chapter(1, "첫 챕터", "핵심 문장입니다."),
                             dict(title="슬라이드 이론", points=["이론 설명"], note="이론 노트")]).data})])
    nb = new_notebook(cells=[
        new_markdown_cell("# #99 테스트 한번에 끝내기\n**0단계 · 시험**"),
        new_markdown_cell("## 학습 목표\n- 슬라이드를 만든다"),
        new_markdown_cell("## 첫 챕터\n<!-- chapter: 1 -->\n> **이 챕터의 핵심**: 핵심 문장입니다."),
        deck,
        new_markdown_cell("### 요점\n- **굵게** 첫째\n- `code` 둘째\n\n설명 문단은 노트로 갑니다."),
        fig, code,
        new_markdown_cell("## 정리\n<!-- chapter: 2 -->\n| 개념 | 뜻 |\n|---|---|\n| 비트 | 0 또는 1 |"),
    ])
    nbformat.write(nb, path)


def test_make_slides_html(tmp_path, browser):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import make_slides
    nb = tmp_path / "notebook.ipynb"
    _slides_notebook(nb)
    out = make_slides.build(nb, tmp_path / "deck.html", run=False)
    html = out.read_text(encoding="utf-8")
    assert html.count("<section ") >= 8
    assert html.count("<small>챕터</small>01") == 1 and 'class="s-raw"' in html and "슬라이드 이론" in html   # 표지는 한 장으로 합쳐짐
    pg = browser.new_page(viewport={"width": 1280, "height": 800})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(out.as_uri())
    n = pg.evaluate("SuanDeck.N")
    fig = next(i for i in range(n) if pg.evaluate(f"SuanDeck.go({i}),!!document.querySelector('section.active .fig')"))
    pg.wait_for_timeout(400)
    assert pg.locator("section.active .fig-host .sv").count() == 1
    assert pg.evaluate("document.querySelector('section.active .fig-host .sv')._svStep.cur") == 0
    pg.keyboard.press("ArrowRight")           # 그림의 단계가 먼저 넘어갑니다
    pg.keyboard.press("ArrowRight")
    assert pg.evaluate("SuanDeck.cur") == fig
    assert pg.evaluate("document.querySelector('section.active .fig-host .sv')._svStep.cur") == 2
    pg.keyboard.press("ArrowRight")           # 마지막 단계 다음은 다음 슬라이드
    assert pg.evaluate("SuanDeck.cur") == fig + 1
    assert pg.evaluate(f"document.querySelectorAll('.deck>section')[{fig}].querySelector('.fig-host').childElementCount") == 0
    pg.keyboard.press("n")
    assert pg.is_visible("#notes") and "print(1 + 2)" in pg.inner_text("#notes")
    pg.emulate_media(reduced_motion="reduce")
    for i in range(n):                        # 어떤 슬라이드도 넘치지 않습니다
        pg.evaluate(f"SuanDeck.go({i})")
        pg.wait_for_timeout(600 if i == fig else 100)
        assert pg.evaluate("(()=>{const b=document.querySelector('section.active .sb');return !b||b.scrollHeight<=b.clientHeight+2})()"), i
    assert not errs
    pg.close()


def test_block_photos():
    import suanviz as sv
    ph = dict(src="https://example.org/a.jpg", caption="주판", credit="X · CC BY-SA 3.0", link="https://example.org/f")
    h = sv.slide_html(dict(title="t", gallery=[ph, ph], columns=[("A", ["a"], ph), ("B", ["b"])]))[1]
    h += sv.slide_html(dict(title="t", points=["p"], image=ph))[1]
    assert h.count('class="s-ph') == 4 and "사진: <a href" in h and 'referrerpolicy="no-referrer"' in h
    b = sv.block(title="t", gallery=[ph]).data
    assert "s-gal" in b and "s-cr" in b


def test_stack_stairs():
    import suanviz as sv
    h = sv.stack([dict(title="a", code="x"), dict(title="b", code="y", via="v")], layout="stairs").data
    assert '"layout": "stairs"' in h and "stairs" in h and "사람에게 가까운 말" in h


def test_play_animation():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    import suanviz as sv
    fig, ax = plt.subplots(figsize=(2, 1))
    anim = FuncAnimation(fig, lambda k: ax.set_title(str(k)), frames=3, interval=100)
    h = sv.play(anim).data
    plt.close(fig)
    assert h.count("data:image/png;base64,") == 4 and "L=true" in h and "anim-controls" not in h and "<button" not in h


def test_terminal():
    import suanviz as sv
    h = sv.terminal([dict(cmd="mkdir a", add=["h/a/"], desc="d"), dict(cmd="cd a", cwd="h/a")],
                    tree=["h/"], cwd="h", home="h", prompt="{cwd} $ ").data
    assert '"cmd": "mkdir a"' in h and "treebox" in h and "<li>" in h


def test_memory():
    import suanviz as sv
    h = sv.memory("a = 1\nb = a", [dict(line=0, names={"a": 1}, objects={1: ("int", "1")}),
                                   dict(line=1, names={"a": 1, "b": 1}, objects={1: ("int", "1")}, desc="d")]).data
    assert '"names": {"a": "1", "b": "1"}' in h and "mspace" in h


def test_gitgraph():
    commits, lanes, steps = sv._git_sim(["commit a", "commit b", "switch -c f", "commit c", "switch main",
                                         "commit d", "merge f", "push", "reset HEAD~1"])
    assert lanes == ["main", "f"]
    merge = steps[6]["refs"]["main"]
    assert len(commits[merge]["parents"]) == 2
    assert steps[7]["refs"]["origin/main"] == merge
    # reset 뒤에도 origin/main이 병합 커밋을 가리키므로 흐려지지 않음
    assert merge not in steps[8]["ghost"]
    _, _, st2 = sv._git_sim(["commit a", "commit b", "reset HEAD~1"])
    assert st2[2]["ghost"] == [st2[1]["refs"]["main"]]
    _, _, st3 = sv._git_sim(["commit a", "switch -c f", "commit b", "switch main", "merge f"])
    assert st3[-1]["out"] == "Fast-forward"
    c4, _, st4 = sv._git_sim(["commit a", "switch -c f", "commit b", "switch main", "commit c", "merge f conflict", "commit fix"])
    assert st4[5]["conflict"] and len(c4[st4[6]["refs"]["main"]]["parents"]) == 2
    html = sv.gitgraph(["commit a", "commit b"], title="t").data
    assert "sv-git-" in html and "git commit" in html


def test_cmem():
    import json, re
    h = sv.cmem("int main(void) {\n    int a = 5;\n    int *p = &a;\n}", [
        dict(line=1, stack=[dict(fn="main", vars=[dict(name="a", type="int", value=5)])], desc="a"),
        dict(line=2, stack=[dict(fn="main", vars=[dict(name="a", type="int", value=5), dict(name="p", type="int*", value="&a", to="a")]),
                            dict(fn="f", vars=[])],
             heap=[dict(id="h1", type="int[2]", cells=[1, 2], freed=True)], desc="p"),
    ], autoplay=False)
    data = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    st = data["steps"]
    assert st[0]["heap"] == [] and st[1]["stack"][0]["fn"] == "f"      # 최근 함수가 맨 위
    assert st[1]["heap"][0]["freed"] is True
    assert "스택" in h.data and "힙" in h.data


def test_hashtable():
    import json, re
    h = sv.hashtable([("사과", 3000), ("배", 5000), ("귤", 2000), ("사과", 3500)], size=5, find=["귤", "수박"], autoplay=False)
    data = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    st = data["steps"]
    assert st[0]["count"] == 0 and st[-1]["count"] == 3                  # 같은 키는 값만 바뀜
    assert "충돌" in st[3]["title"] and st[3]["bucket"] == st[2]["bucket"]  # 배와 귤은 같은 칸
    assert st[4]["table"][st[1]["bucket"]][0] == ["사과", "3500"]
    assert st[5]["hit"] == 1 and st[6]["hit"] is None                    # 귤은 두 번째에서 찾고, 수박은 없음


def test_linked():
    import json, re
    h = sv.linked(["A", "B", "C"], [("push_front", "X"), ("insert_after", "A", "Y"), ("remove", "B"),
                                    ("find", "Q"), ("append", "D"), ("reverse",)], autoplay=False)
    st = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))["steps"]
    order = lambda s: [n["label"] for n in sorted((n for n in s["nodes"] if n["y"] == 0 and not n.get("none")), key=lambda n: n["x"])]
    assert order(st[0]) == ["A", "B", "C"]
    assert order(st[-1]) == ["D", "C", "Y", "A", "X"]                     # 넣기 · 지우기 · 붙이기 · 뒤집기
    assert any(s["title"] == "Q 없음" for s in st)
    assert st[-1]["ptr"]["head"] == next(n["id"] for n in st[-1]["nodes"] if n["label"] == "D")


def test_graph_hide_labels():
    import json, re
    h = sv.graph([1, 2, 3], [(1, 2), (1, 3)], [dict(hide=[3]), dict(labels={1: "9"})], autoplay=False)
    st = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))["steps"]
    assert st[0]["hide"] == ["3"] and st[1]["labels"] == {"1": "9"}


def test_sort_merge_quick():
    import random
    random.seed(1)
    for algo in ("merge", "quick"):
        for _ in range(20):
            data = [random.randint(0, 20) for _ in range(random.randint(1, 12))]
            F = sv._sort_frames(data, algo, limit=10_000)
            assert F[-1]["values"] == sorted(data), (algo, data)


def test_dptable():
    import json, re
    h = sv.dptable([""], [0, 1, 2], [dict(cells=[(0, 0, 0), (0, 1, 1)]), dict(cell=(0, 2), value=1, **{"from": [(0, 0), (0, 1)]})], autoplay=False)
    d = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    assert d["steps"][1]["cell"] == [0, 2] and d["steps"][1]["from"] == [[0, 0], [0, 1]] and d["steps"][0]["cells"][1] == [0, 1, "1"]


def test_gantt():
    import json, re
    h = sv.gantt([("P1", 0, 3), ("P2", 1, 2)], [("P1", 0, 3), ("P2", 3, 5)], autoplay=False)
    d = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    st = {r["name"]: r for r in d["stats"]}
    assert st["P2"]["finish"] == 5 and st["P2"]["turnaround"] == 4 and st["P2"]["waiting"] == 2
    assert d["avg_w"] == 1 and d["steps"][-1]["final"]
    s1 = next(s for s in d["steps"] if s["t"] == 1)
    assert s1["run"] == "P1" and s1["ready"] == ["P2"]


def test_cpu():
    import json, re
    h = sv.cpu(["SET R0, 1", "HALT"], [dict(pc=0, reg=[1, 0, 0, 0], mem=[3]), dict(pc=1, phase="execute")], mem_size=4, autoplay=False)
    d = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    assert d["program"][1] == [1, "HALT", ""] and d["memSize"] == 4
    assert d["steps"][0]["mem"] == [3, 0, 0, 0] and d["steps"][1]["reg"] == [0, 0, 0, 0]



def test_encap():
    import json, re
    h = sv.encap([dict(name="응용"), dict(name="전송", hdr="TCP"), dict(name="네트워크", hdr="IP"), dict(name="물리")], "GET /", autoplay=False)
    d = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    assert [(s["layer"], s["side"]) for s in d["steps"]] == [(0, "send"), (1, "send"), (2, "send"), (3, "wire"), (2, "recv"), (1, "recv"), (0, "recv")]
    assert d["layers"][1]["color"] and d["payload"] == "GET /"



def test_btree():
    levels = sv._bplus(range(1, 28), 4)
    assert [len(lv) for lv in levels] == [1, 3, 9]
    assert levels[0][0]["keys"] == [10, 19] and levels[-1][0]["keys"] == [1, 2, 3]
    import json, re
    h = sv.btree(range(1, 28), [14, 100], autoplay=False)
    d = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    last = d["steps"][-1]
    assert last["mark"] == "miss" and d["steps"][3]["mark"] == "hit" and d["steps"][3]["path"] == [[0, 0], [1, 1], [2, 4]]



def test_testrun():
    import json, re
    h = sv.testrun(["t1", "t2"], [dict(code="a", status={"t1": "fail"}), dict(code="b", status={"t1": "pass", "t2": "pass"})], autoplay=False)
    d = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    assert d["tests"] == ["t1", "t2"] and d["steps"][1]["status"]["t2"] == "pass"


def test_web():
    import json, re
    h = sv.web("<h1>hi</h1>", "h1{color:red}", "console.log(1)", steps=[dict(css="h1{color:blue}", hl="h1")], console=True)
    d = json.loads(re.search(r"const D=(\{.*?\});\n", h.data, re.S).group(1))
    assert d["src"]["css"] == "h1{color:red}" and d["steps"][0]["hl"] == ["h1"]
    assert 'sandbox="allow-scripts allow-forms"' in h.data and "allow-same-origin" not in h.data
    assert "wlog" in h.data


def test_journey_and_chapter_strip():
    import suanviz as sv
    h = sv.title_card("26", "머신러닝", stage="5단계 · 머신러닝", chapters=["머신러닝이란", "데이터 나누기와 일반화", "정리"]).data
    assert "이번 편의 자리" in h and "#26 여기" in h and 'class="jr here"' in h
    assert sv._CTX["chapters"] == ["머신러닝이란", "데이터 나누기와 일반화"]
    c = sv.block(sv.chapter(2, "데이터 나누기와 일반화", "핵심")).data
    assert "s-jt" in c and "챕터 <b>2</b> / 2" in c
    # 덱: 오프닝 · 정리가 섞여도 번호는 챕터 배지와 같게
    ctx = dict(stage="5단계 · 머신러닝", chapters=["오프닝: 예", "머신러닝이란", "데이터 나누기와 일반화", "정리"],
               idx=2, nums=["오프닝", 1, 2, "정리"])
    s = sv._cover_html(dict(kind="chapter", n=2, title="데이터 나누기와 일반화", ctx=ctx))
    assert "챕터 <b>2</b> / 2" in s and s.count('class="done"') == 2 and s.count('class="now"') == 1
    assert sv._stage_no("단계 없음") == 0 and sv._journey_html(dict(stage="", chapters=[])).startswith("<h2")


def test_split_code_and_short_title():
    """긴 코드는 맨 바깥 문장 앞에서 20줄 이하로 나누고, 긴 주석 제목은 낱말 중간에서 자르지 않습니다."""
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("make_slides", pathlib.Path(__file__).parent.parent / "scripts" / "make_slides.py")
    ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)
    short = ["x = 1"] * 18
    assert ms.split_code(short) == [short]
    funcs = []
    for k in range(4):
        funcs += [f"def f{k}(a):", "    b = a + 1", "    c = b * 2", "    d = c - 3", "    e = d / 4", "    return e", "", ""]
    parts = ms.split_code(funcs)
    assert len(parts) == 2 and all(len(p) <= ms.SPLIT_AT for p in parts)
    assert all(p[0].startswith("def ") for p in parts)                      # 함수 한가운데에서 끊지 않음
    cls = ["class A:"] + [l if not l or l.startswith(" ") else "    " + l for l in
                          [("    " + x if x and not x.startswith("def") else ("    " + x if x else x)) for x in funcs]]
    parts = ms.split_code(cls)
    assert len(parts) == 2 and parts[1][0] == "class A:  # (이어서)"        # 클래스 중간이면 머리줄을 다시 보여 줌
    text = ['s = """'] + ["줄"] * 30 + ['"""']
    assert ms.split_code(text) == [text]                                    # 세 따옴표 문자열 안에서는 끊지 않음
    assert ms.short_title("rebase: main이 앞서 나간 사이 만든 기능 브랜치를 최신 main 위로 옮겨 기록을 한 줄로") == "rebase"
    t = ms.short_title("가" * 10 + " " + "나" * 30 + " " + "다" * 20)
    assert t.endswith("…") and len(t) <= 48


def test_css_placeholders_are_replaced():
    """CSS 안의 글꼴 자리표(FONT · MONO)가 실제 글꼴 이름으로 바뀌었는지 확인합니다."""
    import re

    for name in dir(sv):
        value = getattr(sv, name)
        if isinstance(value, str) and name.isupper() and len(value) > 200:
            left = re.findall(r"font(?:-family)?:[^;}]*\b(?:FONT|MONO)\b", value)
            assert not left, f"{name}: {left[:3]}"
    html = sv.block(title="글꼴", points=["가", "나"])._repr_html_()
    assert not re.search(r"font(?:-family)?:[^;}]*\b(?:FONT|MONO)\b", html)
