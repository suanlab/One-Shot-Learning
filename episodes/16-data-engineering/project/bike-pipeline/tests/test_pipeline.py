import json
from datetime import datetime

import duckdb
import pyarrow.parquet as pq
import pytest

import main
from bikepipe import clean, dag, extract, source, store, warehouse

DAY = "2027-04-01"


@pytest.fixture(scope="module")
def api():
    srv, base = source.serve(flaky=0.5)
    yield srv, base
    srv.shutdown()


# ---------------------------------------------------------------- 연습용 API
def test_source_is_deterministic():
    assert source.rentals(DAY) == source.rentals(DAY)
    assert source.weather(DAY) == source.weather(DAY)


def test_rain_lowers_rentals():
    days = [f"2027-04-{d:02d}" for d in range(1, 29)]
    rainy = [len(source.rentals(d)) for d in days if source.weather(d)["rain_mm"] >= 10]
    dry = [len(source.rentals(d)) for d in days if source.weather(d)["rain_mm"] == 0]
    assert rainy and dry and sum(rainy) / len(rainy) < sum(dry) / len(dry)


# ---------------------------------------------------------------- 수집
def test_fetch_retries_and_gets_every_page(api):
    srv, base = api
    logs = []
    rows = extract.fetch_rentals(base, DAY, size=500, log=logs.append)
    assert len(rows) == len(source.rentals(DAY))
    assert any("503" in line for line in logs)          # 실패를 겪고도 다 받음


def test_client_error_is_not_retried(api):
    _, base = api
    with pytest.raises(Exception, match="404"):
        extract.get_json(f"{base}/nope", log=lambda *_: None)


def test_land_overwrites(tmp_path):
    extract.land(tmp_path, DAY, "x", [1, 2, 3])
    p = extract.land(tmp_path, DAY, "x", [4])
    assert json.loads(p.read_text()) == [4]
    assert not list(tmp_path.rglob("*.tmp"))


# ---------------------------------------------------------------- 정제 · 품질
def test_parse_time_two_formats():
    assert clean.parse_time("2027-04-01T08:03:00") == datetime(2027, 4, 1, 8, 3)
    assert clean.parse_time("2027/04/01 08:03") == datetime(2027, 4, 1, 8, 3)


@pytest.mark.parametrize("raw, meters", [(850, 850), ("850m", 850), ("0.9km", 900), (" 1.25km ", 1250)])
def test_parse_distance(raw, meters):
    assert clean.parse_distance(raw) == meters


def test_clean_rules():
    base = dict(rental_id="R1", rent_time="2027-04-01T08:00:00", return_time="2027-04-01T08:12:00",
                rent_station="ST-100", return_station="ST-101", distance="1.5km", user_type=" 정기권")
    rows, report = clean.clean([
        base, dict(base),                                              # 중복
        dict(base, rental_id="R2", return_station=None),               # 반납 없음
        dict(base, rental_id="R3", return_time="2027-04-01T07:00:00"),  # 거꾸로
        dict(base, rental_id="R4", distance=987654),                   # 이상값
    ])
    assert [r["rental_id"] for r in rows] == ["R1"]
    assert rows[0]["distance_m"] == 1500 and rows[0]["user_type"] == "정기권" and rows[0]["duration_min"] == 12.0
    assert report["중복 제거"] == 1 and report["반납 대여소 없음"] == 1
    assert report["반납이 대여보다 빠름"] == 1 and report["거리 이상값"] == 1


def test_quality_passes_after_clean_and_catches_problems():
    rows, _ = clean.clean(source.rentals(DAY))
    assert clean.check_quality(rows) == []
    bad = rows[:3] + [dict(rows[0])] + [dict(rows[1], user_type="??")]
    problems = clean.check_quality(bad)
    assert any("겹칩니다" in p for p in problems) and any("이용권" in p for p in problems)


# ---------------------------------------------------------------- 저장 · 적재
def test_partition_is_idempotent(tmp_path):
    rows, _ = clean.clean(source.rentals(DAY))
    store.write_partition(rows, tmp_path, DAY)
    p = store.write_partition(rows, tmp_path, DAY)
    assert pq.read_table(p).num_rows == len(rows)
    assert len(list((tmp_path / "lake" / "rentals").iterdir())) == 1


def test_pipeline_end_to_end(tmp_path, monkeypatch, api):
    _, base = api
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(main, "DB", tmp_path / "w.duckdb")
    days = ["2027-04-01", "2027-04-02"]
    assert main.run_days(base, days)
    assert main.run_days(base, days)                      # 두 번 돌려도
    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    expected = sum(len(clean.clean(source.rentals(d))[0]) for d in days)
    assert con.execute("SELECT count(*) FROM fact_rental").fetchone()[0] == expected   # 같은 결과
    joined = con.execute("SELECT count(*) FROM fact_rental f JOIN dim_station s ON f.rent_station = s.station_id "
                         "JOIN dim_date d USING (date)").fetchone()[0]
    assert joined == expected                             # 차원과 빠짐없이 이어짐
    assert [r[0].isoformat() for r in warehouse.daily_report(con)] == days


# ---------------------------------------------------------------- 오케스트레이션
def test_dag_runs_in_dependency_order():
    order = []
    tasks = [dag.Task(n, lambda c, n=n: order.append(n), deps) for n, deps in
             [("적재", ["저장"]), ("수집", []), ("저장", ["정제"]), ("정제", ["수집"])]]
    assert set(dag.run(tasks, log=lambda *_: None).values()) == {"성공"}
    assert order == ["수집", "정제", "저장", "적재"]


def test_dag_retries_then_skips_downstream():
    calls = {"n": 0}

    def flaky(ctx):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("잠깐 안 됨")

    status = dag.run([dag.Task("a", flaky, retries=2), dag.Task("b", lambda c: 1, ["a"])], log=lambda *_: None)
    assert status == {"a": "성공", "b": "성공"} and calls["n"] == 3
    status = dag.run([dag.Task("a", lambda c: 1 / 0), dag.Task("b", lambda c: 1, ["a"])], log=lambda *_: None)
    assert status == {"a": "실패", "b": "건너뜀"}
