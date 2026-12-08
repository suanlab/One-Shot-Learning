"""정제(Transform): 지저분한 원본을 규칙대로 고치고, 고칠 수 없는 것은 걸러 냅니다."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

SCHEMA = {                     # 정제 뒤의 열 이름과 타입 (Parquet에도 이대로 저장)
    "rental_id": str, "rent_time": datetime, "return_time": datetime,
    "rent_station": str, "return_station": str, "distance_m": int,
    "duration_min": float, "user_type": str,
}
USER_TYPES = {"정기권", "일일권"}


def parse_time(s: str) -> datetime:
    """'2027-04-01T08:03:00'과 '2027/04/01 08:03' 두 형식을 모두 읽습니다."""
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    raise ValueError(f"모르는 시각 형식: {s!r}")


def parse_distance(v) -> int:
    """850 · '850m' · '0.9km' → 미터(정수)"""
    if isinstance(v, (int, float)):
        return int(v)
    m = re.fullmatch(r"\s*([\d.]+)\s*(km|m)?\s*", str(v))
    if not m:
        raise ValueError(f"모르는 거리: {v!r}")
    return int(round(float(m[1]) * (1000 if m[2] == "km" else 1)))


def clean(records: list[dict]) -> tuple[list[dict], Counter]:
    """(정제한 행, 규칙별로 몇 건을 고치거나 버렸는지)"""
    out, seen, report = [], set(), Counter(입력=len(records))
    for r in records:
        if r["rental_id"] in seen:
            report["중복 제거"] += 1
            continue
        seen.add(r["rental_id"])
        if not r.get("return_station"):
            report["반납 대여소 없음"] += 1
            continue
        start, end = parse_time(r["rent_time"]), parse_time(r["return_time"])
        if "/" in r["rent_time"]:
            report["시각 형식 통일"] += 1
        minutes = (end - start).total_seconds() / 60
        if minutes <= 0:
            report["반납이 대여보다 빠름"] += 1
            continue
        meters = parse_distance(r["distance"])
        if not isinstance(r["distance"], int):
            report["거리 단위 통일"] += 1
        if meters > 50_000:
            report["거리 이상값"] += 1
            continue
        user = r["user_type"].strip()
        if user != r["user_type"]:
            report["이용권 공백 제거"] += 1
        out.append(dict(rental_id=r["rental_id"], rent_time=start, return_time=end,
                        rent_station=r["rent_station"], return_station=r["return_station"],
                        distance_m=meters, duration_min=round(minutes, 1), user_type=user))
    report["출력"] = len(out)
    return out, report


def check_quality(rows: list[dict]) -> list[str]:
    """적재 전에 지켜야 할 약속을 검사합니다. 어긋나면 그 내용을 돌려줍니다(비어 있으면 통과)."""
    problems = []
    if len({r["rental_id"] for r in rows}) != len(rows):
        problems.append("rental_id가 겹칩니다")
    for col, typ in SCHEMA.items():
        bad = sum(1 for r in rows if not isinstance(r.get(col), typ))
        if bad:
            problems.append(f"{col}: 타입이 {typ.__name__}가 아닌 값 {bad}개")
    if any(not 0 < r["duration_min"] <= 24 * 60 for r in rows):
        problems.append("이용 시간이 0분 이하이거나 하루를 넘습니다")
    if any(r["user_type"] not in USER_TYPES for r in rows):
        problems.append("모르는 이용권 종류가 있습니다")
    if not rows:
        problems.append("행이 하나도 없습니다")
    return problems
