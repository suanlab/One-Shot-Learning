"""CSV 읽기: 자료형을 정해서 읽고, 시각은 datetime으로"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def read_orders(path=None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "orders.csv", parse_dates=["ordered_at"],
                       dtype={"store_id": "category", "menu_id": "string", "member_id": "string", "payment": "string"})


def read_stores(path=None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "stores.csv")


def read_menu(path=None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "menu.csv")
