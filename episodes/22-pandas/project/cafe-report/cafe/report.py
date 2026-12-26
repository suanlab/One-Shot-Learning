"""리포트: 표와 그래프를 out/ 에 저장하고 마크다운 요약을 만듭니다."""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from . import analyze as A


def build(df, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans KR", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):   # 한글 글꼴
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    st, mon, hb = A.by_store(df), A.monthly(df), A.hour_by_store(df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    st["sales"].div(1e6).plot.barh(ax=axes[0], color="#427EF0", title="가게별 매출 (백만 원)")
    mon.div(1e6).plot(ax=axes[1], marker="o", color="#6D319E", title="월별 매출 (백만 원)")
    axes[2].imshow(hb.to_numpy(), aspect="auto", cmap="Blues")
    axes[2].set_yticks(range(len(hb.index)), hb.index); axes[2].set_xticks(range(len(hb.columns)), hb.columns)
    axes[2].set_title("가게 × 시간대 잔 수")
    plt.tight_layout(); fig.savefig(out / "charts.png", dpi=110); plt.close(fig)
    lines = ["# 카페 매출 리포트 (2027년 1 ~ 6월)", "",
             f"- 총매출 {df['sales'].sum():,}원 · 주문 {df['order_id'].nunique():,}건 · {df['qty'].sum():,}잔",
             f"- 매출 1위 가게: {st.index[0]} ({st['sales'].iloc[0]:,}원)",
             f"- 가장 많이 팔린 메뉴: {A.top_menu(df, 1).index[0][1]}",
             f"- 가장 바쁜 시간: {int(df.groupby('hour')['qty'].sum().idxmax())}시", "",
             "## 가게별", "", st.to_markdown(floatfmt=",.0f") if _has_tabulate() else st.to_string(), "",
             "![차트](charts.png)", ""]
    path = out / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
