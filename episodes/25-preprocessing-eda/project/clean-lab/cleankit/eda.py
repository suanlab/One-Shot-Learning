"""탐색적 데이터 분석(EDA) 도우미: 한눈에 보는 요약 표와 그림 한 장."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, NAVY, PURPLE, GRAY, YELLOW = "#427EF0", "#003096", "#6D319E", "#C9CED8", "#FCC000"


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """열마다 자료형 · 결측 비율 · 고유값 수 · 예시 값"""
    return pd.DataFrame({
        "자료형": df.dtypes.astype(str),
        "결측(%)": (df.isna().mean() * 100).round(1),
        "고유값": df.nunique(),
        "예시": [", ".join(map(str, df[c].dropna().unique()[:3])) for c in df.columns],
    })


def missing_map(df: pd.DataFrame, ax=None, n: int = 200):
    """앞의 n행에서 비어 있는 칸을 색으로 (가로: 열, 세로: 행)"""
    ax = ax or plt.gca()
    m = df.head(n).isna().to_numpy()
    ax.imshow(m, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["#EEF4FE", PURPLE]), interpolation="nearest")
    ax.set_xticks(range(df.shape[1]), [f"{c} {df[c].isna().mean() * 100:.0f}%" for c in df.columns], fontsize=9.5, rotation=55, ha="right")
    ax.set_yticks([]); ax.set_ylabel(f"행 {n}개")
    return ax


def overview(df: pd.DataFrame, title: str = "중고차 매물 한눈에 보기"):
    """가격 분포 · 차령 · 차급 · 사고 이력 · 주행거리 · 결측 지도"""
    d = df.dropna(subset=["가격"])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    ax = axes[0, 0]
    ax.hist(d["가격"], bins=50, color=BLUE, edgecolor="white")
    ax.set(title="가격 분포: 오른쪽 꼬리가 길다", xlabel="가격 (만 원)", ylabel="매물 수")
    ax = axes[0, 1]
    g = d.assign(차령=(d["등록일"].dt.year - d["연식"]).astype(float)).groupby("차령")["가격"].median()
    ax.plot(g.index, g.values, marker="o", color=NAVY, lw=2)
    ax.set(title="차령이 1년 늘 때마다 값이 내려감", xlabel="차령 (년)", ylabel="가격 중앙값 (만 원)")
    ax = axes[0, 2]
    order = d.groupby("차급", observed=True)["가격"].median().sort_values().index
    ax.boxplot([d.loc[d["차급"] == s, "가격"] for s in order], tick_labels=list(order), showfliers=False,
               patch_artist=True, boxprops=dict(facecolor="#EEF4FE", edgecolor=NAVY), medianprops=dict(color=YELLOW, lw=2.5))
    ax.set(title="차급별 가격 (이상값 점은 숨김)", ylabel="가격 (만 원)")
    ax = axes[1, 0]
    acc = d["사고이력"].astype(object).fillna("모름")
    lv = ["없음", "있음", "모름"]
    med = [d.loc[acc == v, "가격"].median() for v in lv]
    bars = ax.bar(lv, med, color=[GRAY, PURPLE, YELLOW])
    ax.bar_label(bars, labels=[f"{m:,.0f}" for m in med], padding=3)
    ax.set(title="사고 이력별 가격 중앙값: 「모름」도 정보", ylabel="만 원")
    ax = axes[1, 1]
    ax.scatter(d["주행거리"] / 10000, d["가격"], s=6, alpha=.25, color=BLUE)
    ax.set(title="주행거리와 가격", xlabel="주행거리 (만 km)", ylabel="가격 (만 원)", yscale="log")
    missing_map(df, axes[1, 2])
    axes[1, 2].set_title("결측 지도 (보라 = 비어 있음)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, x=.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    return fig
