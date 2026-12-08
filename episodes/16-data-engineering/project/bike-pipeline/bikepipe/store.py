"""저장(Load ①): 정제한 행을 날짜별 폴더에 Parquet 파일로 씁니다 (데이터 레이크)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ARROW_SCHEMA = pa.schema([
    ("rental_id", pa.string()), ("rent_time", pa.timestamp("s")), ("return_time", pa.timestamp("s")),
    ("rent_station", pa.string()), ("return_station", pa.string()), ("distance_m", pa.int32()),
    ("duration_min", pa.float32()), ("user_type", pa.string()),
])


def write_partition(rows: list[dict], root: Path, day: str) -> Path:
    """lake/rentals/date=YYYY-MM-DD/part-0.parquet. 같은 날을 다시 쓰면 그 폴더만 통째로 바꿉니다(멱등)."""
    part = Path(root) / "lake" / "rentals" / f"date={day}"
    tmp = part.with_name(part.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    table = pa.Table.from_pylist(rows, schema=ARROW_SCHEMA)
    pq.write_table(table, tmp / "part-0.parquet", compression="zstd")
    shutil.rmtree(part, ignore_errors=True)
    tmp.rename(part)
    return part / "part-0.parquet"
