"""한 번 정해 두고 모든 그래프에 쓰는 스타일: 글꼴 · 색 · 여백"""
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 범주 색: 서로 잘 구별되고 색약에도 구별되도록 밝기를 다르게 고른 다섯 색 + 강조용 노랑
PALETTE = ["#003096", "#427EF0", "#A842EA", "#6D319E", "#7F8796"]
ACCENT = "#FCC000"
GRAY = "#C9CED8"
INK = "#1A1F36"


def korean_font() -> str | None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans KR", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
        if name in have:
            return name
    return None


def use() -> None:
    """matplotlib 전역 스타일: 위 · 오른쪽 테두리 없음, 옅은 가로 격자, 한글 글꼴, 차분한 색 순서."""
    font = korean_font()
    plt.rcParams.update({
        **({"font.family": font} if font else {}),
        "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9AA3B5", "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlesize": 14,
        "axes.titlelocation": "left", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E3E9F6", "grid.linewidth": 1,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "xtick.color": "#555D70", "ytick.color": "#555D70", "legend.frameon": False,
        "figure.dpi": 100, "savefig.bbox": "tight",
    })


def highlight_colors(labels, focus) -> list:
    """강조할 항목만 진한 색, 나머지는 회색: 「무엇을 보라는 그래프인가」를 색으로 말합니다."""
    focus = {focus} if isinstance(focus, str) else set(focus)
    return [PALETTE[0] if lab in focus else GRAY for lab in labels]
