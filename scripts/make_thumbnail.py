"""유튜브 썸네일(1280×720)과 쇼츠 표지(1080×1920)를 채널 브랜드 디자인으로 만듭니다.

사용법:
    # A안: 주제를 크게
    uv run scripts/make_thumbnail.py 01 "컴퓨터 개론 한번에 끝내기" --hook "0과 1에서 ChatGPT까지"
    # B안: 질문(훅)을 크게
    uv run scripts/make_thumbnail.py 01 "컴퓨터 개론 한번에 끝내기" --hook "ChatGPT에 질문하면 무슨 일이?" --variant B
    # 오른쪽(쇼츠는 가운데)에 그림 넣기: 슬라이드 캡처, 그림 PNG 등
    uv run scripts/make_thumbnail.py 01 "컴퓨터 개론 한번에 끝내기" --image review/gpu.png --badge "2시간"
    # 쇼츠 표지
    uv run scripts/make_thumbnail.py 01 "컴퓨터 개론 한번에 끝내기" --shorts --hook "GPU가 AI에 강한 이유"

결과는 episodes/NN-*/thumbnails/ 에 PNG로 저장합니다 (폴더가 없으면 thumbnails/).
글꼴은 설치된 한글 글꼴(Pretendard, Apple SD Gothic Neo, 맑은 고딕, Noto Sans KR 순)을 씁니다.
"""
import argparse
import base64
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import suanviz as sv  # noqa: E402

FONT = sv.FONT
B = sv.BRAND


def bits_bg(w: int, h: int) -> str:
    import random

    rnd = random.Random(7)
    out = []
    for r in range(h // 34 + 1):
        for c in range(w // 30 + 1):
            q = rnd.random()
            col = "#BFD3FB" if q < .06 else "#D9C6EC" if q < .09 else "#FFE38A" if q < .11 else "#EEF2FA"
            out.append(f'<text x="{c * 30 + 6}" y="{r * 34 + 24}" fill="{col}">{rnd.choice("01")}</text>')
    return (f'<svg width="{w}" height="{h}" style="position:absolute;inset:0;font:700 20px ui-monospace,Menlo,Consolas,monospace">'
            + "".join(out) + "</svg>")


def page(inner: str, w: int, h: int) -> str:
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0}}body{{width:{w}px;height:{h}px;overflow:hidden;font-family:{FONT};word-break:keep-all}}
.wrap{{position:relative;width:{w}px;height:{h}px;background:#fff;overflow:hidden}}
.fade{{position:absolute;inset:0;background:radial-gradient(ellipse 75% 85% at 35% 50%,rgba(255,255,255,.97) 50%,rgba(255,255,255,.6) 85%,rgba(255,255,255,.2))}}
.stripe{{position:absolute;left:0;right:0;bottom:0;height:16px;display:grid;grid-template-columns:1fr 1fr 1fr}}
.brand{{display:flex;align-items:center;gap:12px;font-weight:900;font-size:30px}}
.ep{{background:{B['navy']};color:#fff;font-weight:900;border-radius:18px;box-shadow:8px 8px 0 {B['yellow']}}}
.badge{{background:{B['yellow']};color:{B['navy']};font-weight:900;border-radius:12px}}
.lg .dz{{stroke:#A2A2A2;stroke-width:6;stroke-dasharray:7 7;stroke-linecap:round}}
.lg .sp{{fill:none;stroke:{B['navy']};stroke-width:13;stroke-linejoin:round;stroke-linecap:round}}
.lg .nd{{fill:#fff;stroke:{B['navy']};stroke-width:7}}.lg .ng{{fill:#fff;stroke:#A2A2A2;stroke-width:6}}
</style></head><body><div class="wrap">{bits_bg(w, h)}<div class="fade"></div>{inner}
<div class="stripe"><i style="background:{B['sky']}"></i><i style="background:{B['navy']}"></i><i style="background:{B['purple']}"></i></div>
</div></body></html>"""


def brand_html(size=30) -> str:
    return (f'<div class="brand" style="font-size:{size}px">{sv._logo_svg(int(size * 1.9))}'
            f'<span><span style="color:{B["sky"]}">이수안</span> <span style="color:{B["navy"]}">컴퓨터</span> '
            f'<span style="color:{B["purple"]}">연구소</span></span></div>')


def img_tag(path, style) -> str:
    if not path:
        return ""
    data = base64.b64encode(Path(path).read_bytes()).decode()
    mime = "image/png" if str(path).lower().endswith(".png") else "image/jpeg"
    return f'<img src="data:{mime};base64,{data}" style="{style}">'


def thumbnail(ep, title, hook, variant, image, badge) -> tuple[str, int, int]:
    topic = title.replace("한번에 끝내기", "").strip()
    e = html.escape
    right = (img_tag(image, "position:absolute;right:56px;top:150px;width:520px;height:420px;object-fit:contain;"
                            "border-radius:24px;box-shadow:0 18px 50px rgba(0,48,150,.18);background:#fff")
             or f'<div style="position:absolute;right:70px;top:170px;opacity:.95">{sv._logo_svg(400)}</div>')
    badge_html = (f'<span class="badge" style="font-size:34px;padding:8px 20px;position:absolute;right:60px;top:52px">{e(badge)}</span>'
                  if badge else "")
    if variant == "A":
        size = 150 if len(topic) <= 5 else 120 if len(topic) <= 8 else 96
        inner = f"""<div style="position:absolute;left:64px;top:46px">{brand_html(32)}</div>{badge_html}{right}
<div style="position:absolute;left:64px;top:168px;width:{'640' if image else '700'}px">
  <span class="ep" style="font-size:46px;padding:4px 24px 8px">#{e(ep)}</span>
  <div style="font-size:{size}px;font-weight:900;color:{B['navy']};line-height:1.08;margin-top:26px;letter-spacing:-.02em">{e(topic)}</div>
  <div style="font-size:64px;font-weight:900;color:{B['purple']};margin-top:8px">한번에 끝내기</div>
  {f'<div style="font-size:40px;font-weight:800;color:{B["sky"]};margin-top:18px">{e(hook)}</div>' if hook else ''}
</div>"""
    else:
        inner = f"""<div style="position:absolute;left:64px;top:46px">{brand_html(32)}</div>{badge_html}{right}
<div style="position:absolute;left:64px;top:170px;width:{'660' if image else '720'}px">
  <div style="font-size:92px;font-weight:900;color:{B['navy']};line-height:1.12;letter-spacing:-.02em">{e(hook or topic)}</div>
  <div style="display:flex;align-items:center;gap:18px;margin-top:34px"><span class="ep" style="font-size:38px;padding:4px 20px 8px">#{e(ep)}</span>
  <span style="font-size:44px;font-weight:900;color:{B['purple']}">{e(title)}</span></div>
</div>"""
    return page(inner, 1280, 720), 1280, 720


def shorts(ep, title, hook, image) -> tuple[str, int, int]:
    e = html.escape
    mid = img_tag(image, "width:960px;max-height:900px;object-fit:contain;border-radius:28px;box-shadow:0 18px 50px rgba(0,48,150,.18);background:#fff") \
        or sv._logo_svg(560)
    inner = f"""<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;padding:90px 60px 120px;text-align:center">
  {brand_html(40)}
  <div style="font-size:{96 if len(hook or '') <= 14 else 80}px;font-weight:900;color:{B['navy']};line-height:1.15;margin-top:70px;letter-spacing:-.02em">{e(hook or title)}</div>
  <div style="flex:1;display:flex;align-items:center;justify-content:center;margin:40px 0">{mid}</div>
  <span class="ep" style="font-size:44px;padding:6px 26px 10px">#{e(ep)}</span>
  <div style="font-size:50px;font-weight:900;color:{B['purple']};margin-top:26px">{e(title)}</div>
  <div style="font-size:32px;font-weight:700;color:#555d70;margin-top:14px">전체 강의는 채널에서 · One-Shot Learning 2027</div>
</div>"""
    return page(inner, 1080, 1920), 1080, 1920


def render(html_text: str, w: int, h: int, out: Path) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": w, "height": h})
        pg.set_content(html_text)
        pg.wait_for_timeout(400)
        pg.screenshot(path=str(out))
        b.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ep")
    ap.add_argument("title", help="예: 컴퓨터 개론 한번에 끝내기")
    ap.add_argument("--hook", default="", help="한 줄 훅. A안에서는 작은 글씨, B안·쇼츠에서는 큰 글씨")
    ap.add_argument("--variant", choices=["A", "B"], default="A")
    ap.add_argument("--image", help="넣을 그림 (PNG·JPG)")
    ap.add_argument("--badge", default="", help="오른쪽 위 노란 배지, 예: 2시간")
    ap.add_argument("--shorts", action="store_true", help="쇼츠 표지(1080×1920)로 만듭니다")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()

    ep = a.ep.zfill(2)
    if a.shorts:
        doc, w, h = shorts(ep, a.title, a.hook, a.image)
    else:
        doc, w, h = thumbnail(ep, a.title, a.hook, a.variant, a.image, a.badge)
    if a.output:
        out = Path(a.output)
    else:
        eps = sorted((ROOT / "episodes").glob(f"{ep}-*"))
        folder = (eps[0] if eps else ROOT) / "thumbnails"
        slug = "".join(ch for ch in (a.hook or a.title) if ch.isalnum())[:20]
        out = folder / (f"shorts-{slug}.png" if a.shorts else f"thumbnail-{a.variant}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    render(doc, w, h, out)
    print(f"만들었습니다: {out} ({w}×{h})")


if __name__ == "__main__":
    main()
