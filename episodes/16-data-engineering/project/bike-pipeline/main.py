"""공공자전거 데이터 파이프라인

  uv run main.py run --date 2027-04-01                    # 하루치: 수집 → 정제 → 검사 → 저장 → 적재
  uv run main.py backfill --start 2027-04-01 --end 2027-04-14   # 지난 날짜 한꺼번에
  uv run main.py report                                   # 웨어하우스에서 보고서

--api를 주지 않으면 연습용 공공 API(bikepipe/source.py)를 내 컴퓨터에 띄워서 씁니다.
진짜 공공데이터 API로 바꿀 때는 extract.py의 주소와 필드 이름만 맞추면 됩니다.
"""
from __future__ import annotations

import argparse
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from bikepipe import clean, dag, extract, source, store, warehouse

ROOT = Path(os.environ.get("BIKE_ROOT", Path(__file__).parent / "data"))
DB = ROOT / "warehouse.duckdb"


def day_tasks(base: str, day: str) -> list[dag.Task]:
    def t_extract(ctx):
        return extract.extract_day(base, ROOT, day)

    def t_clean(ctx):
        import json
        raw = json.loads((ROOT / "raw" / f"date={day}" / "rentals.json").read_text(encoding="utf-8"))
        rows, report = clean.clean(raw)
        print("   ", " · ".join(f"{k} {v}" for k, v in report.items()))
        return rows

    def t_check(ctx):
        problems = clean.check_quality(ctx["정제"])
        if problems:
            raise ValueError("; ".join(problems))
        return "통과"

    def t_store(ctx):
        return store.write_partition(ctx["정제"], ROOT, day)

    return [
        dag.Task("수집", t_extract, retries=2),
        dag.Task("정제", t_clean, ["수집"]),
        dag.Task("품질 검사", t_check, ["정제"]),
        dag.Task("레이크 저장", t_store, ["품질 검사"]),
    ]


def run_days(base: str, days: list[str]) -> bool:
    ok = True
    for day in days:
        print(f"── {day}")
        status = dag.run(day_tasks(base, day))
        ok &= all(v == "성공" for v in status.values())
    status = dag.run([dag.Task("웨어하우스 적재", lambda ctx: warehouse.build(ROOT, DB).close())])
    return ok and status["웨어하우스 적재"] == "성공"


def report() -> None:
    import duckdb
    if not DB.exists():
        raise SystemExit("웨어하우스가 아직 없습니다. 먼저 run 또는 backfill을 실행하세요.")
    con = duckdb.connect(str(DB), read_only=True)
    print(f"{'날짜':<11}{'요일':<3}{'대여':>6}{'평균(분)':>9}{'기온':>7}{'비(mm)':>8}")
    for d, wd, n, avg, t, rain in warehouse.daily_report(con):
        print(f"{d!s:<11}{wd:<3}{n:>7,}{avg:>9}{t:>7}{rain:>8}")
    print("\n붐비는 대여소")
    for district, name, n in warehouse.top_stations(con):
        print(f"  {district} {name}: {n:,}건")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    kst = timezone(timedelta(hours=9))                  # 「어제」는 한국 시각 기준 (서버가 UTC여도 같게)
    r.add_argument("--date", default=str(datetime.now(kst).date() - timedelta(days=1)))
    b = sub.add_parser("backfill")
    b.add_argument("--start", required=True)
    b.add_argument("--end", required=True)
    sub.add_parser("report")
    for s in (r, b):
        s.add_argument("--api", help="공공 API 주소 (생략하면 연습용 API를 띄움)")
    a = p.parse_args(argv)
    if a.cmd == "report":
        report()
        return 0
    base = a.api or source.serve()[1]
    if a.cmd == "run":
        days = [a.date]
    else:
        d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
        days = [str(d0 + timedelta(i)) for i in range((d1 - d0).days + 1)]
    return 0 if run_days(base, days) else 1


if __name__ == "__main__":
    raise SystemExit(main())
