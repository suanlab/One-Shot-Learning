"""정제: 중복 · 표기 흔들림 · 이상값 · 결측을 처리하고, 무엇을 고쳤는지 기록합니다."""
import pandas as pd

PAYMENT = {"카드": "카드", "앱": "앱", "app": "앱", "현금": "현금"}


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"원래 행": len(df)}
    out = df.drop_duplicates()
    log["중복 제거"] = len(df) - len(out)
    pay = out["payment"].str.strip().str.lower().map(PAYMENT)
    log["결제 표기 통일"] = int((out["payment"] != pay).sum())
    out = out.assign(payment=pay.astype("category"))
    ok_qty = out["qty"].between(1, 10)
    log["수량 이상 제거"] = int((~ok_qty).sum())
    out = out[ok_qty]
    no_menu = out["menu_id"].isna()
    log["메뉴 없음 제거"] = int(no_menu.sum())
    out = out[~no_menu]
    out = out.assign(is_member=out["member_id"].notna())
    log["남은 행"] = len(out)
    return out.reset_index(drop=True), log


def enrich(orders: pd.DataFrame, stores: pd.DataFrame, menu: pd.DataFrame) -> pd.DataFrame:
    """가게 · 메뉴 정보를 붙이고 매출 · 날짜 열을 만듭니다."""
    df = (orders.merge(menu, on="menu_id", how="left", validate="many_to_one")
                .merge(stores, on="store_id", how="left", validate="many_to_one"))
    t = df["ordered_at"]
    return df.assign(
        sales=df["qty"] * df["price"],
        date=t.dt.normalize(), month=t.dt.month, hour=t.dt.hour,
        weekday=t.dt.dayofweek, weekend=t.dt.dayofweek >= 5,
    )
