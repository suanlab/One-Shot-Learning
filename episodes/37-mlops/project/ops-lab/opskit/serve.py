"""서빙: 들어온 요청을 검사하고(스키마), 모델로 해지 확률을 돌려줌. 지연 시간도 잼."""
import time

import numpy as np
import pandas as pd

from churn import FEATURES

SCHEMA = {"age": (14, 100), "tenure": (0, 240), "fee": (0, 300), "calls": (0, 50), "usage": (0, 1000),
          "contract": (0, 1), "app": (0, 1)}


def validate(records):
    """요청(사전 목록) → 문제 목록. 빠진 칸 · 숫자가 아님 · 범위 밖을 잡음."""
    errors = []
    for i, r in enumerate(records):
        for f, (lo, hi) in SCHEMA.items():
            v = r.get(f)
            if v is None: errors.append(f"{i}번: {f} 없음"); continue
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v != v:
                errors.append(f"{i}번: {f} = {v!r} 숫자가 아님"); continue
            if not lo <= v <= hi: errors.append(f"{i}번: {f} = {v} 범위 {lo} ~ {hi} 밖")
    return errors


class Predictor:
    def __init__(self, model, version="?"):
        self.model, self.version, self.latency_ms = model, version, []

    def predict(self, records):
        errs = validate(records)
        if errs: return {"ok": False, "errors": errs, "version": self.version}
        t0 = time.perf_counter()
        p = self.model.predict_proba(pd.DataFrame(records)[FEATURES])[:, 1]
        self.latency_ms.append((time.perf_counter() - t0) * 1000)
        return {"ok": True, "churn_prob": np.round(p, 4).tolist(), "version": self.version}
