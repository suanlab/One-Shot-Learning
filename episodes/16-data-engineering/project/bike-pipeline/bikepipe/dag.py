"""아주 작은 오케스트레이터: 작업들의 의존 관계(DAG)대로 순서를 정해 실행하고, 실패하면 다시 시도합니다."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from graphlib import TopologicalSorter


@dataclass
class Task:
    name: str
    fn: Callable[[dict], object]
    deps: list[str] = field(default_factory=list)
    retries: int = 0


def run(tasks: list[Task], ctx: dict | None = None, log=print) -> dict[str, str]:
    """{작업 이름: "성공" | "실패" | "건너뜀"}. 앞 작업이 실패하면 그 뒤에 매달린 작업은 건너뜁니다."""
    ctx = {} if ctx is None else ctx
    by = {t.name: t for t in tasks}
    status: dict[str, str] = {}
    for name in TopologicalSorter({t.name: t.deps for t in tasks}).static_order():
        t = by[name]
        if any(status.get(d) != "성공" for d in t.deps):
            status[name] = "건너뜀"
            log(f"⏭ {name}: 앞 작업이 실패해 건너뜀")
            continue
        for attempt in range(t.retries + 1):
            t0 = time.perf_counter()
            try:
                ctx[name] = t.fn(ctx)
                status[name] = "성공"
                log(f"✔ {name} ({time.perf_counter() - t0:.2f}초)")
                break
            except Exception as e:  # noqa: BLE001 — 어떤 오류든 기록하고 다시 시도
                status[name] = "실패"
                log(f"✘ {name}: {e}" + (f" → 다시 시도 {attempt + 1}/{t.retries}" if attempt < t.retries else ""))
    return status
