"""거짓말하는 그래프와 고친 그래프를 나란히 그립니다."""
import matplotlib.pyplot as plt
import numpy as np

from .style import GRAY, PALETTE


def truncated_axis(a=96.0, b=98.0, labels=("A사", "B사")):
    """막대 그래프의 세로축을 0이 아닌 곳에서 자르면 2% 차이가 몇 배로 보입니다."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, lo, name in zip(axes, (95, 0), ("세로축을 95에서 시작", "세로축을 0에서 시작")):
        ax.bar(labels, [a, b], color=[GRAY, PALETTE[0]], width=.55)
        ax.set_ylim(lo, 100); ax.set_title(name)
    return fig, axes


def area_scaling(a=1.0, b=2.0):
    """값이 2배일 때 원의 지름을 2배로 그리면 넓이는 4배가 됩니다. 넓이를 값에 비례시켜야 합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, mode, name in zip(axes, ("diam", "area"), ("지름을 2배 (넓이 4배)", "넓이를 2배 (지름 √2배)")):
        for x, v, c in ((0, a, GRAY), (2.4, b, PALETTE[0])):
            r = 0.5 * (v if mode == "diam" else np.sqrt(v))
            ax.add_patch(plt.Circle((x, 0), r, color=c))
        ax.set_xlim(-1.2, 3.6); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(name)
    return fig, axes


def cherry_pick(series, start, end):
    """일부 기간만 잘라 보여 주면 추세가 반대로 보일 수 있습니다."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    part = series.loc[start:end]
    axes[0].plot(part.index, part.to_numpy(), color=PALETTE[0], lw=2.4); axes[0].set_title(f"{start} ~ {end}만 보면")
    axes[1].plot(series.index, series.to_numpy(), color=GRAY, lw=1.6)
    axes[1].plot(part.index, part.to_numpy(), color=PALETTE[0], lw=2.4); axes[1].set_title("전체 기간을 보면")
    return fig, axes
