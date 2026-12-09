"""자주 쓰는 그래프를 「읽히게」 그리는 함수들. 모두 (fig, ax)를 돌려줘서 더 꾸밀 수 있습니다."""
import matplotlib.pyplot as plt
import numpy as np

from .style import ACCENT, GRAY, INK, PALETTE, highlight_colors


def ranked_bar(values, title="", focus=None, unit="", ax=None):
    """비교: 큰 순서로 정렬한 가로 막대, 값은 막대 끝에 바로 적고 축은 지웁니다."""
    s = values.sort_values()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7, 0.45 * len(s) + 1))
    colors = highlight_colors(s.index, focus) if focus is not None else PALETTE[1]
    bars = ax.barh(s.index.astype(str), s.to_numpy(), color=colors)
    ax.bar_label(bars, labels=[f"{v:,.0f}{unit}" for v in s], padding=4, fontsize=10, color=INK)
    ax.set_title(title); ax.xaxis.set_visible(False); ax.spines[["bottom", "left"]].set_visible(False); ax.grid(False)
    ax.tick_params(left=False)
    return fig, ax


def labeled_lines(df, title="", focus=None, ax=None):
    """추세: 범례 대신 선 끝에 이름을 바로 붙이고, 강조할 선만 색을 줍니다."""
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(8, 4))
    for i, col in enumerate(df.columns):
        on = focus is None or col in ([focus] if isinstance(focus, str) else focus)
        color = PALETTE[i % len(PALETTE)] if on else GRAY
        ax.plot(df.index, df[col], color=color, lw=2.6 if on else 1.4, zorder=3 if on else 2)
        ax.annotate(str(col), (df.index[-1], df[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10, color=color, fontweight="bold" if on else "normal")
    ax.set_title(title)
    return fig, ax


def dist_compare(groups: dict, title="", ax=None, bins=30):
    """분포 비교: 같은 구간의 히스토그램을 반투명으로 겹치고, 중앙값을 세로선으로."""
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(8, 4))
    allv = np.concatenate([np.asarray(v, float) for v in groups.values()])
    edges = np.histogram_bin_edges(allv, bins=bins)
    for (name, v), c in zip(groups.items(), PALETTE[1:]):
        ax.hist(v, bins=edges, alpha=.5, color=c, label=name)
        ax.axvline(np.median(v), color=c, lw=2, ls="--")
    ax.legend(); ax.set_title(title)
    return fig, ax


def annotate_point(ax, x, y, text):
    """중요한 점 하나에 설명을 붙입니다 (그래프가 말하려는 것)."""
    ax.scatter([x], [y], s=80, color=ACCENT, zorder=5, edgecolor=INK)
    ax.annotate(text, (x, y), xytext=(12, 12), textcoords="offset points", fontsize=10.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=.8))


def small_multiples(df, by, x, y, ncols=3, title="", sharey=True):
    """작은 그래프 여러 개: 범주마다 같은 축으로 나란히 (한 그래프에 다 겹치는 대신)."""
    keys = list(df[by].drop_duplicates())
    nrows = -(-len(keys) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows), sharex=True, sharey=sharey, squeeze=False)
    for ax, k in zip(axes.flat, keys):
        for other in keys:                                   # 다른 범주는 옅은 회색으로 배경에
            d = df[df[by] == other]
            ax.plot(d[x], d[y], color=GRAY if other != k else PALETTE[0], lw=2.4 if other == k else .8,
                    zorder=3 if other == k else 1)
        ax.set_title(str(k), fontsize=11)
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig, axes
