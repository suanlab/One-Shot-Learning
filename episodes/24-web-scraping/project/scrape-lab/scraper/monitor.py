"""날마다 모은 값을 SQLite에 쌓고, 어제와 오늘을 비교해 바뀐 것을 찾습니다."""
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """CREATE TABLE IF NOT EXISTS prices(
    day INTEGER, id INTEGER, title TEXT, price INTEGER, stock INTEGER,
    PRIMARY KEY (day, id))"""


def save(db: Path | str, day: int, df: pd.DataFrame) -> int:
    """그날의 값 · 재고를 저장합니다. 같은 날을 다시 저장하면 덮어씁니다."""
    with sqlite3.connect(db) as con:
        con.execute(SCHEMA)
        con.executemany("INSERT OR REPLACE INTO prices VALUES (?, ?, ?, ?, ?)",
                        [(day, int(r.id), r.title, int(r.price), int(r.stock)) for r in df.itertuples()])
    return len(df)


def load(db: Path | str) -> pd.DataFrame:
    with sqlite3.connect(db) as con:
        return pd.read_sql("SELECT * FROM prices ORDER BY day, id", con)


def changes(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """두 날의 표를 id로 맞붙여 값이 바뀌었거나 재고 상태가 바뀐 책만 남깁니다."""
    m = old.merge(new, on=["id", "title"], suffixes=("_전", "_후"))
    m["변화"] = ""
    down, up = m.price_후 < m.price_전, m.price_후 > m.price_전
    m.loc[down, "변화"] = "할인"
    m.loc[up, "변화"] = "인상"
    out_now = (m.stock_전 > 0) & (m.stock_후 == 0)
    back = (m.stock_전 == 0) & (m.stock_후 > 0)
    m.loc[out_now, "변화"] = (m.loc[out_now, "변화"] + " 품절").str.strip()
    m.loc[back, "변화"] = (m.loc[back, "변화"] + " 다시 입고").str.strip()
    m["차이"] = m.price_후 - m.price_전
    keep = m[m["변화"] != ""]
    return keep[["id", "title", "price_전", "price_후", "차이", "stock_전", "stock_후", "변화"]].reset_index(drop=True)
