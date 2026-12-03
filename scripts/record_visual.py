"""노트북의 그림 하나를 영상(mp4·gif)이나 이미지(png)로 뽑습니다. 쇼츠, 슬라이드, 썸네일 재료로 씁니다.

사용법:
    # 그림 셀을 #@title 이름으로 찾아 가로 영상으로 (슬라이드·본편 인서트)
    uv run scripts/record_visual.py episodes/01-computer-intro/notebook.ipynb --cell "질문 하나의 여정" --seconds 16
    # 쇼츠용 세로 영상: 위에 훅, 아래에 편 제목을 넣습니다
    uv run scripts/record_visual.py episodes/01-computer-intro/notebook.ipynb --cell "CPU와 GPU" \\
        --shorts --hook "GPU가 AI에 강한 이유" --seconds 20
    # 한 장면만 PNG로 (몇 초 뒤의 모습)
    uv run scripts/record_visual.py episodes/01-computer-intro/notebook.ipynb --cell "언어 계층" --format png --at 6
    # 단계를 정해진 간격으로 직접 넘기며 녹화 (자동 재생 대신)
    uv run scripts/record_visual.py ... --step-every 2.5
    # sv.save_html()로 저장한 파일도 됩니다
    uv run scripts/record_visual.py my_visual.html --format gif

결과는 노트북 옆의 media/ 폴더에 저장합니다. mp4·gif에는 ffmpeg가 필요합니다.
"""
import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import suanviz as sv  # noqa: E402


def cell_html(nb_path: Path, key: str) -> tuple[str, str]:
    """노트북을 실행하고, 제목(#@title)이나 코드에 key가 들어간 셀의 HTML 출력을 돌려줍니다."""
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(nb_path, as_version=4)
    cands = [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and key in c.source.split("\n", 1)[0]]
    cands = cands or [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and key in c.source]
    if not cands:
        raise SystemExit(f"「{key}」가 들어간 코드 셀을 찾지 못했습니다")
    target = cands[0]
    nb.cells = nb.cells[: target + 1]           # 그 셀까지만 실행합니다
    NotebookClient(nb, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(nb_path.parent)}}).execute()
    outs = [o for o in nb.cells[target].get("outputs", []) if "text/html" in o.get("data", {})]
    if not outs:
        imgs = [o for o in nb.cells[target].get("outputs", []) if "image/png" in o.get("data", {})]
        if imgs:
            return f'<img src="data:image/png;base64,{imgs[-1]["data"]["image/png"]}" style="max-width:100%">', key
        raise SystemExit("그 셀에 그림(HTML·PNG) 출력이 없습니다")
    first = nb.cells[target].source.split("\n", 1)[0]
    title = re.sub(r"\{.*\}", "", first.replace("#@title", "")).strip() or key
    return outs[-1]["data"]["text/html"], title


def stage_page(inner: str, w: int, h: int, *, shorts: bool, hook: str, caption: str, zoom: float,
               controls: bool = False) -> str:
    """그림을 화면 가운데에 놓고, 가로·세로 모두 들어가도록 배율을 맞춥니다."""
    B = sv.BRAND
    e = html.escape
    head = foot = ""
    if shorts:
        head = (f'<div style="text-align:center;padding:70px 50px 0">'
                f'<div style="font-size:34px;font-weight:900"><span style="color:{B["sky"]}">이수안</span> '
                f'<span style="color:{B["navy"]}">컴퓨터</span> <span style="color:{B["purple"]}">연구소</span></div>'
                f'<div style="font-size:78px;font-weight:900;color:{B["navy"]};line-height:1.15;margin-top:40px">{e(hook)}</div></div>')
        foot = f'<div style="text-align:center;padding:0 40px 90px;font-size:38px;font-weight:900;color:{B["purple"]}">{e(caption)}</div>'
    body = (f'<div style="display:flex;flex-direction:column;height:{h}px">{head}'
            f'<div id="area" style="flex:1;min-height:0;display:flex;align-items:center;justify-content:center;overflow:hidden">'
            f'<div id="shot" style="width:{560 if shorts else 1000}px">{inner}</div></div>{foot}</div>')
    fit = (f"<script>setTimeout(()=>{{const s=document.getElementById('shot'),a=document.getElementById('area');"
           f"const z={zoom or 0}||Math.min(a.clientWidth*0.95/s.offsetWidth,a.clientHeight*0.95/s.offsetHeight,2.2);"
           f"s.style.zoom=z;}},150);</script>")
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>body{{margin:0;background:#fff;font-family:{sv.FONT};'
            f'width:{w}px;height:{h}px;overflow:hidden;word-break:keep-all}}'
            f'#shot img,.animation img{{max-width:100%;height:auto}}.animation{{max-width:100%}}#shot{{padding:6px}}'
            + ('' if controls else '.sv .bar.needjs,.sv .bar .hint{display:none!important}') + '</style></head>'
            f'<body>{body}{fit}</body></html>')


def trim_white(path: Path, margin: int = 16) -> None:
    """가로 화면 PNG의 흰 여백을 잘라 그림만 남깁니다 (썸네일·슬라이드에 넣기 좋게)."""
    from PIL import Image, ImageChops

    im = Image.open(path).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).point(lambda v: 255 if v > 6 else 0).getbbox()
    if box:
        l, t, r, b = box
        im.crop((max(0, l - margin), max(0, t - margin), min(im.width, r + margin), min(im.height, b + margin))).save(path)


def start_matplotlib(pg) -> None:
    """Matplotlib 애니메이션(to_jshtml)은 재생 버튼을 눌러야 움직이므로 눌러 줍니다."""
    pg.evaluate("""()=>{document.querySelectorAll('.animation button, button').forEach(b=>{
        const t=(b.getAttribute('title')||'')+(b.getAttribute('onclick')||'');
        if(/play_animation|Play/.test(t)&&!/reverse/i.test(t)){b.click();}});}""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="노트북(.ipynb) 또는 sv.save_html로 저장한 .html")
    ap.add_argument("--cell", default="", help="그림 셀의 #@title 이름 일부 (노트북일 때)")
    ap.add_argument("--format", choices=["mp4", "gif", "png", "webm"], default="mp4")
    ap.add_argument("--size", default="", help="가로x세로, 예: 1920x1080 (기본: 쇼츠면 1080x1920, 아니면 1920x1080)")
    ap.add_argument("--shorts", action="store_true", help="세로 쇼츠 화면 (위에 훅, 아래에 편 제목)")
    ap.add_argument("--hook", default="", help="쇼츠 위쪽 큰 글씨")
    ap.add_argument("--caption", default="", help="쇼츠 아래쪽 글씨 (기본: 노트북의 편 제목)")
    ap.add_argument("--zoom", type=float, default=0, help="그림 확대 배율 (기본: 화면에 맞춤)")
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--at", type=float, default=3, help="png일 때 몇 초 뒤의 모습을 찍을지")
    ap.add_argument("--step-every", type=float, default=0, help="자동 재생 대신 이 간격(초)으로 → 키를 눌러 넘깁니다")
    ap.add_argument("--controls", action="store_true", help="◀ ▶ 같은 조작 버튼도 화면에 남깁니다")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()

    src = Path(a.source).resolve()
    if src.suffix == ".ipynb":
        if not a.cell:
            raise SystemExit("--cell로 그림 셀의 이름을 알려 주세요")
        inner, name = cell_html(src, a.cell)
        if not a.caption:
            import nbformat
            nb = nbformat.read(src, as_version=4)
            a.caption = next((c.source.splitlines()[0][2:] for c in nb.cells
                              if c.cell_type == "markdown" and c.source.startswith("# ")), "")
    else:
        inner, name = src.read_text(encoding="utf-8"), src.stem
    w, h = (1080, 1920) if a.shorts else (1920, 1080)
    if a.size:
        w, h = map(int, a.size.lower().split("x"))
    zoom = a.zoom
    if a.step_every:
        inner = inner.replace('"autoplay": true', '"autoplay": false')
    doc = stage_page(inner, w, h, shorts=a.shorts, hook=a.hook or name, caption=a.caption, zoom=zoom,
                     controls=a.controls)

    folder = src.parent / "media"
    slug = re.sub(r"[^\w가-힣]+", "-", name).strip("-")[:30] or "visual"
    out = Path(a.output) if a.output else folder / f"{slug}{'-shorts' if a.shorts else ''}.{a.format}"
    out.parent.mkdir(parents=True, exist_ok=True)

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        if a.format == "png":
            pg = b.new_page(viewport={"width": w, "height": h})
            pg.set_content(doc)
            start_matplotlib(pg)
            pg.wait_for_timeout(int(a.at * 1000))
            pg.screenshot(path=str(out))
            if not a.shorts:
                trim_white(out)
        else:
            ctx = b.new_context(viewport={"width": w, "height": h}, record_video_dir=tmp,
                                record_video_size={"width": w, "height": h})
            pg = ctx.new_page()
            pg.set_content(doc)
            start_matplotlib(pg)
            if a.step_every:
                pg.click(".sv .caption, .sv", timeout=3000)
                t = 0.0
                while t < a.seconds:
                    pg.wait_for_timeout(int(a.step_every * 1000))
                    pg.keyboard.press("ArrowRight")
                    t += a.step_every
            else:
                pg.wait_for_timeout(int(a.seconds * 1000))
            video = pg.video.path()
            ctx.close()
            webm = Path(video)
            if a.format == "webm":
                shutil.copy(webm, out)
            else:
                if not shutil.which("ffmpeg"):
                    raise SystemExit("mp4·gif로 바꾸려면 ffmpeg가 필요합니다. --format webm을 쓰거나 ffmpeg를 설치하세요")
                if a.format == "mp4":
                    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.4", "-i", str(webm), "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
                else:
                    gw = min(w, 960)
                    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.4", "-i", str(webm), "-vf",
                           f"fps=12,scale={gw}:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse", str(out)]
                subprocess.run(cmd, check=True)
        b.close()
    print(f"만들었습니다: {out} ({w}×{h})")


if __name__ == "__main__":
    main()
