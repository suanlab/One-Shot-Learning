"""실습용 가상 고객 이탈 데이터 (실제 데이터 아님): 통신사 고객 한 달치 = 행 하나.

- 특성 7개: 나이 · 가입 개월 · 월 요금 · 상담 전화 · 데이터 사용량 · 약정 · 앱 사용
- 해지(churn)는 특성으로 정한 확률에서 뽑음 (로지스틱).
- 시간이 지나며 세상이 바뀜:
  · 7월(6)부터 요금 인상 → 월 요금 분포가 오른쪽으로 (데이터 드리프트)
  · 10월(9)부터 경쟁사가 위약금 대납 · 무제한 요금제 → 약정 고객도 떠나고, 많이 쓰는 고객이 더 떠남 (개념 드리프트)
"""
import hashlib

import numpy as np
import pandas as pd

FEATURES = ["age", "tenure", "fee", "calls", "usage", "contract", "app"]
KO = {"age": "나이", "tenure": "가입 개월", "fee": "월 요금", "calls": "상담 전화", "usage": "사용량(GB)",
      "contract": "약정", "app": "앱 사용", "churn": "해지"}
PRICE_UP, COMPETITOR = 6, 9          # 요금 인상 달 · 경쟁사 등장 달


def make_month(month=0, n=3000, seed=None):
    """month(0 = 1월) 한 달치 고객 n명 → DataFrame(특성 7개 + month + churn)."""
    rng = np.random.default_rng(1000 + month if seed is None else seed)
    age = rng.normal(42, 12, n).clip(19, 79).round()
    tenure = rng.exponential(26, n).clip(1, 120).round()
    fee = rng.normal(55, 14, n).clip(15, 120) + (13 if month >= PRICE_UP else 0)
    calls = rng.poisson(1.1 + (0.4 if month >= COMPETITOR else 0), n)
    usage = rng.lognormal(2.4, .6, n).clip(0.5, 150).round(1)
    contract = (rng.random(n) < .45).astype(int)
    app = (rng.random(n) < .6).astype(int)
    z = (-1.1 - 0.025 * tenure + 0.035 * (fee - 55) + 0.45 * calls - 1.0 * contract - 0.35 * app
         - 0.012 * (age - 42))
    if month >= COMPETITOR:                                       # 개념 드리프트: 관계 자체가 바뀜
        z += 1.4 * contract + 0.08 * (usage - 12)                  # 위약금 대납: 약정이 더는 붙잡지 못함 · 많이 쓰는 고객이 무제한으로
    churn = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame(dict(age=age, tenure=tenure, fee=fee.round(1), calls=calls, usage=usage,
                             contract=contract, app=app, month=month, churn=churn))


def make_history(months=range(12), n=3000):
    return pd.concat([make_month(m, n) for m in months], ignore_index=True)


def data_hash(df):
    """데이터 버전: 내용이 한 칸이라도 바뀌면 달라지는 짧은 지문 (SHA-256 앞 12자리)."""
    h = pd.util.hash_pandas_object(df, index=False).values
    return hashlib.sha256(h.tobytes()).hexdigest()[:12]
