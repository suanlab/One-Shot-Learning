"""분석: groupby · pivot_table · resample로 질문에 답합니다."""
import pandas as pd

WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]


def by_store(df):
    return (df.groupby("store", observed=True)
              .agg(orders=("order_id", "nunique"), cups=("qty", "sum"), sales=("sales", "sum"))
              .assign(avg_order=lambda t: (t["sales"] / t["orders"]).round())
              .sort_values("sales", ascending=False))


def top_menu(df, k=5):
    return (df.groupby(["category", "menu"], observed=True)["qty"].sum()
              .sort_values(ascending=False).head(k))


def monthly(df):
    return df.set_index("ordered_at").resample("MS")["sales"].sum()


def hour_by_store(df):
    """가게 × 시간대 잔 수 (히트맵용)."""
    return df.pivot_table(index="store", columns="hour", values="qty", aggfunc="sum", fill_value=0, observed=True)


def category_share(df):
    t = df.pivot_table(index="month", columns="category", values="sales", aggfunc="sum", observed=True)
    return t.div(t.sum(axis=1), axis=0).round(3)


def member_vs_guest(df):
    return df.groupby("is_member").agg(orders=("order_id", "nunique"), avg_sales=("sales", "mean")).round(0)


def weekday_avg(df):
    daily = df.groupby(["date", "weekday"])["sales"].sum().reset_index()
    s = daily.groupby("weekday")["sales"].mean().round()
    s.index = [WEEKDAYS[i] for i in s.index]
    return s
