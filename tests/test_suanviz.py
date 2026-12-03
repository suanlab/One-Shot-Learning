"""suanviz 부품 검사: HTML이 안전하게 만들어지는지, 브라우저에서 오류 없이 그려지는지 확인합니다.

    uv run pytest tests            # 전체
    uv run pytest tests -k "not browser"   # 브라우저 없이 빠르게
"""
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
    }


def script_of(h):
    return re.search(r"<script>(.*)</script>", h.data, re.S).group(1)


def test_script_cannot_be_closed_by_data():
    for name, h in all_components().items():
        js = script_of(h)
        assert "</script" not in js.lower(), name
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


@pytest.mark.parametrize("name", ["title", "pipeline", "bars", "cards", "hash"])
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


def test_browser_keyboard_steps(browser):
    pg, _ = page_for(browser, sv.pipeline([dict(title=str(i)) for i in range(5)], autoplay=False).data)
    pg.click(".caption")
    pg.keyboard.press("ArrowRight")
    pg.keyboard.press("ArrowRight")
    assert pg.inner_text(".caption").startswith("3.")
    pg.keyboard.press("ArrowLeft")
    assert pg.inner_text(".caption").startswith("2.")
