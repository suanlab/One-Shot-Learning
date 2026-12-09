"""pixel-lab: 사진을 NumPy 배열로 다루는 이미지 편집기

    uv run main.py info  [사진]                 모양 · 자료형 · 채널별 평균
    uv run main.py edit  사진 결과.png 효과...   효과를 차례로 적용 (gray blur sharpen edges sepia invert
                                                 flip rotate mosaic posterize kmeans equalize bright+0.1 contrast1.3)
    uv run main.py demo                          실습 사진에 모든 효과를 적용해 out/ 에 저장
    uv run main.py bench                         반복문 vs NumPy 속도 비교
사진을 주지 않으면 data/sample.png(실습용으로 그린 풍경)를 씁니다.
"""
import sys
import time
from pathlib import Path

import numpy as np

from pixlab import adjust, color, filters, geometry, io

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "data" / "sample.png"

EFFECTS = {
    "gray": adjust.grayscale, "sepia": adjust.sepia, "invert": adjust.invert, "equalize": adjust.equalize,
    "blur": filters.blur, "sharpen": filters.sharpen, "edges": filters.edges,
    "flip": geometry.flip_h, "rotate": geometry.rotate90, "mosaic": geometry.mosaic,
    "posterize": color.posterize, "kmeans": lambda im: color.kmeans_colors(im)[0],
}


def apply(img, name):
    if name.startswith("bright"):
        return adjust.brightness(img, float(name[6:]))
    if name.startswith("contrast"):
        return adjust.contrast(img, float(name[8:]))
    if name not in EFFECTS:
        raise SystemExit(f"모르는 효과: {name}  (가능: {', '.join(EFFECTS)}, bright+0.1, contrast1.3)")
    if img.ndim == 2 and name not in ("blur", "sharpen", "invert", "flip", "rotate", "mosaic", "posterize", "edges", "equalize"):
        img = np.stack([img] * 3, axis=-1)
    return EFFECTS[name](img)


def cmd_info(path=SAMPLE):
    img = io.load(path)
    print(f"{Path(path).name}: 모양 {img.shape} · 자료형 {img.dtype} · 픽셀 {img.shape[0] * img.shape[1]:,}개 · {img.nbytes / 1e6:.2f} MB")
    for c, name in enumerate(["빨강", "초록", "파랑"]):
        print(f"  {name}: 평균 {img[..., c].mean():.3f} · 최소 {img[..., c].min():.3f} · 최대 {img[..., c].max():.3f}")


def cmd_edit(src, dst, *names):
    img = io.load(src)
    for n in names:
        img = apply(img, n)
    io.save(dst, img)
    print(f"{' → '.join(names) or '그대로'}: {dst} 저장 · 모양 {img.shape}")


def cmd_demo():
    img = io.load(SAMPLE)
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    for n in ["gray", "sepia", "invert", "equalize", "blur", "sharpen", "edges", "flip", "rotate", "mosaic", "posterize", "kmeans"]:
        io.save(out / f"{n}.png", apply(img, n))
    print(f"효과 12가지를 {out}/ 에 저장했습니다")


def cmd_bench():
    img = io.load(SAMPLE)
    small = img[:60, :90]
    k = filters.gaussian_kernel(5, 1.2)
    t = time.perf_counter(); a = filters.convolve_loop(small, k); t_loop = time.perf_counter() - t
    t = time.perf_counter(); b = filters.convolve(small, k); t_np = time.perf_counter() - t
    print(f"흐리게 (60 × 90 사진, 5 × 5 커널): 반복문 {t_loop * 1000:.0f}ms · NumPy {t_np * 1000:.2f}ms → {t_loop / t_np:.0f}배 · 결과 같음 {np.allclose(a, b, atol=1e-5)}")
    px = [[tuple(p) for p in row] for row in img.tolist()]
    t = time.perf_counter(); g1 = [[0.299 * r + 0.587 * g + 0.114 * b for r, g, b in row] for row in px]; t_loop = time.perf_counter() - t
    t = time.perf_counter(); g2 = adjust.grayscale(img); t_np = time.perf_counter() - t
    print(f"흑백 ({img.shape[0]} × {img.shape[1]}): 리스트 {t_loop * 1000:.0f}ms · NumPy {t_np * 1000:.2f}ms → {t_loop / t_np:.0f}배 · 결과 같음 {np.allclose(g1, g2, atol=1e-5)}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["demo"]
    {"info": cmd_info, "edit": cmd_edit, "demo": cmd_demo, "bench": cmd_bench}.get(cmd, lambda *a: print(__doc__))(*args)
