"""파이프라인의 안전장치: 데이터 검사와 모델 행동 시험 (CI에서 매번 돌림)."""
import numpy as np

from churn import FEATURES
from .serve import SCHEMA


def data_checks(df):
    """→ [(검사, 통과?, 설명)]"""
    out = [("열이 모두 있음", set(FEATURES + ["churn"]) <= set(df.columns), "특성 7개 + 해지")]
    if not out[0][1]: return out
    out.append(("빈 값 없음", int(df[FEATURES].isna().sum().sum()) == 0, f"빈 칸 {int(df[FEATURES].isna().sum().sum())}개"))
    bad = sum(int(((df[f] < lo) | (df[f] > hi)).sum()) for f, (lo, hi) in SCHEMA.items())
    out.append(("값이 범위 안", bad == 0, f"범위 밖 {bad}개"))
    r = df["churn"].mean()
    out.append(("해지율이 상식 범위 (5 ~ 60%)", .05 <= r <= .6, f"해지율 {r:.1%}"))
    out.append(("행 수 충분 (1,000 이상)", len(df) >= 1000, f"{len(df):,}행"))
    return out


def behavior_tests(model, base_df, n=500, seed=0):
    """모델 행동 시험: 성능 숫자만이 아니라 「상식대로 움직이나」를 봄."""
    rng = np.random.default_rng(seed)
    x = base_df[FEATURES].sample(n, random_state=seed).reset_index(drop=True)
    p = lambda d: model.predict_proba(d[FEATURES])[:, 1]                           # noqa: E731
    base = p(x)
    up = x.copy(); up["fee"] += 30
    calls = x.copy(); calls["calls"] += 3
    noise = x.copy(); noise["age"] = (noise["age"] + rng.choice([-1, 1], n)).clip(19, 79)
    return [
        ("방향: 요금 +30 → 해지 확률이 대체로 오름", np.mean(p(up) >= base - 1e-9), .9),
        ("방향: 상담 전화 +3 → 해지 확률이 대체로 오름", np.mean(p(calls) >= base - 1e-9), .9),
        ("불변: 나이 ±1 → 확률 변화가 작음 (0.05 이하)", np.mean(np.abs(p(noise) - base) <= .05), .95),
        ("범위: 확률이 0 ~ 1 사이", float(np.all((base >= 0) & (base <= 1))), 1.0),
    ]
