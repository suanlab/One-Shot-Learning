"""적재(Load ②): Parquet 레이크 위에 DuckDB로 스타 스키마를 만들고, 분석 쿼리를 돌립니다."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import duckdb


def build(root: Path, db_path: Path | str = ":memory:") -> duckdb.DuckDBPyConnection:
    """사실 테이블 1개 + 차원 테이블 2개. 몇 번을 돌려도 같은 결과가 나오게 CREATE OR REPLACE로 만듭니다."""
    root = Path(root)
    con = duckdb.connect(str(db_path))
    stations = json.loads((root / "raw" / "stations.json").read_text(encoding="utf-8"))
    weather = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "raw").glob("date=*/weather.json"))]
    con.execute("CREATE OR REPLACE TABLE dim_station (station_id VARCHAR PRIMARY KEY, name VARCHAR, district VARCHAR)")
    con.executemany("INSERT INTO dim_station VALUES (?, ?, ?)", [(s["station_id"], s["name"], s["district"]) for s in stations])
    con.execute("""CREATE OR REPLACE TABLE dim_date (date DATE PRIMARY KEY, weekday VARCHAR, is_weekend BOOLEAN,
                   temp_c DOUBLE, rain_mm DOUBLE)""")
    days = "월화수목금토일"
    for w in weather:
        wd = date.fromisoformat(w["date"]).weekday()
        con.execute("INSERT INTO dim_date VALUES (?::DATE, ?, ?, ?, ?)", [w["date"], days[wd], wd >= 5, w["temp_c"], w["rain_mm"]])
    glob = (root / "lake" / "rentals" / "*" / "*.parquet").as_posix()
    con.execute(f"""CREATE OR REPLACE TABLE fact_rental AS
        SELECT rental_id, CAST(date AS DATE) AS date, hour(rent_time) AS hour, rent_station, return_station,
               distance_m, duration_min, user_type
        FROM read_parquet('{glob}', hive_partitioning = true)""")
    return con


def daily_report(con) -> list[tuple]:
    """날짜별 대여 수 · 평균 이용 시간 · 날씨"""
    return con.execute("""
        SELECT d.date, d.weekday, count(*) AS rentals, round(avg(f.duration_min), 1) AS avg_min,
               d.temp_c, d.rain_mm
        FROM fact_rental f JOIN dim_date d USING (date)
        GROUP BY ALL ORDER BY d.date""").fetchall()


def top_stations(con, n: int = 5) -> list[tuple]:
    return con.execute("""
        SELECT s.district, s.name, count(*) AS rentals
        FROM fact_rental f JOIN dim_station s ON f.rent_station = s.station_id
        GROUP BY ALL ORDER BY rentals DESC LIMIT ?""", [n]).fetchall()
