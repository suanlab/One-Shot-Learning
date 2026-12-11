"""요청 스케줄링 모의실험: 정적 배치(한 묶음이 다 끝나야 다음 묶음) vs 연속 배치(끝난 자리에 바로 새 요청).
한 걸음(모든 요청이 토큰 하나씩)의 시간은 실제로 잰 값으로: step(b) = a + c·b."""
import numpy as np


def requests(n=200, rate=20.0, seed=0, lo=8, hi=120):
    """도착 시각(포아송) · 출력 길이(제각각)."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.exponential(1 / rate, n))
    return [dict(id=i, arrive=float(t[i]), length=int(rng.integers(lo, hi + 1))) for i in range(n)]


def simulate(reqs, step, max_batch=16, policy="continuous"):
    """→ 요청마다 {ttft, done, latency} · 처리량 · 낭비한 자리 비율"""
    queue, active, clock, i, slots, used = [], [], 0.0, 0, 0, 0
    res = {}
    reqs = sorted(reqs, key=lambda r: r["arrive"])
    while i < len(reqs) or queue or active:
        while i < len(reqs) and reqs[i]["arrive"] <= clock: queue.append(dict(reqs[i], left=reqs[i]["length"])); i += 1
        if policy == "continuous" or not active:                         # 연속: 매 걸음 빈자리를 채움 · 정적: 묶음이 다 끝나야
            while queue and len(active) < max_batch: active.append(queue.pop(0))
        if not active:
            clock = reqs[i]["arrive"]; continue
        b = len(active) if policy == "continuous" else max(len(active), 1)
        dt = step(b); clock += dt
        width = len(active) if policy == "continuous" else len(active)
        slots += width; used += sum(1 for r in active if r["left"] > 0)
        for r in active:
            if r["left"] > 0:
                if r["left"] == r["length"]: res.setdefault(r["id"], {})["ttft"] = clock - r["arrive"]
                r["left"] -= 1
                if r["left"] == 0: res[r["id"]]["done"] = clock; res[r["id"]]["latency"] = clock - r["arrive"]
        if policy == "continuous": active = [r for r in active if r["left"] > 0]
        elif all(r["left"] == 0 for r in active): active = []
    total = sum(r["length"] for r in reqs)
    span = max(v["done"] for v in res.values()) - reqs[0]["arrive"]
    lat = np.array([v["latency"] for v in res.values()]); ttft = np.array([v["ttft"] for v in res.values()])
    return dict(throughput=total / span, p50=float(np.median(lat)), p95=float(np.percentile(lat, 95)),
                ttft50=float(np.median(ttft)), waste=1 - used / max(1, slots))
