"""실습용 카페 체인 주문 기록을 만듭니다 (가상의 데이터, 일부러 지저분하게).

    python -m cafe.make_data      → data/stores.csv · menu.csv · orders.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

STORES = pd.DataFrame({
    "store_id": ["S1", "S2", "S3", "S4", "S5"],
    "store": ["역앞점", "대학점", "공원점", "오피스점", "주택가점"],
    "district": ["중앙구", "대학구", "중앙구", "업무구", "주택구"],
    "seats": [40, 60, 25, 35, 20],
})
MENU = pd.DataFrame({
    "menu_id": [f"M{i:02d}" for i in range(1, 11)],
    "menu": ["아메리카노", "카페라테", "바닐라라테", "콜드브루", "카푸치노",
             "녹차라테", "자몽에이드", "초코라테", "치즈케이크", "크루아상"],
    "category": ["커피"] * 5 + ["음료"] * 3 + ["디저트"] * 2,
    "price": [4000, 4500, 5000, 4800, 4500, 5000, 5500, 5000, 6000, 3500],
})


def make_orders(n=12_000, seed=2027):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2027-01-01", "2027-06-30", freq="D")
    store_w = np.array([0.30, 0.25, 0.18, 0.17, 0.10])
    store = rng.choice(STORES.store_id, size=n, p=store_w)
    # 날짜: 가게마다 요일 패턴이 다르고(오피스점은 평일, 공원점은 주말), 전체는 달마다 조금씩 늘어남
    wd = days.dayofweek.to_numpy()
    growth = 1 + 0.05 * (days.month.to_numpy() - 1)
    pat = {"S1": np.ones(7), "S2": np.array([1.2, 1.2, 1.2, 1.2, 1.1, .6, .5]), "S3": np.array([.7, .7, .7, .7, .9, 1.9, 2.0]),
           "S4": np.array([1.3, 1.3, 1.3, 1.3, 1.2, .25, .15]), "S5": np.array([.9, .9, .9, .9, 1, 1.4, 1.4])}
    day = np.empty(n, dtype="datetime64[ns]")
    for sid, w7 in pat.items():
        idx = np.where(store == sid)[0]
        w = w7[wd] * growth
        day[idx] = rng.choice(days.to_numpy(), size=len(idx), p=w / w.sum())
    # 시간대: 출근(8시) · 점심(12 ~ 13시) · 오후(15시) 세 봉우리, 오피스점은 아침, 대학점은 오후가 많음
    hour = np.where(rng.random(n) < 0.35, rng.normal(8.6, 0.8, n),
                    np.where(rng.random(n) < 0.55, rng.normal(12.7, 0.9, n), rng.normal(15.5, 1.6, n)))
    hour = np.where(store == "S4", hour - 0.8, np.where(store == "S2", hour + 1.0, hour))
    hour = np.clip(hour, 7, 21.9)
    ts = pd.to_datetime(day) + pd.to_timedelta(hour, unit="h")
    ts = ts.floor("min")
    # 메뉴: 여름(5 ~ 6월)엔 콜드브루 · 자몽에이드 증가
    month = ts.month.to_numpy()
    base = np.array([28, 18, 8, 7, 6, 6, 4, 5, 9, 9], float)
    menu = np.empty(n, dtype=object)
    for m in range(1, 7):
        w = base.copy()
        if m >= 5:
            w[3] *= 2.2; w[6] *= 2.5
        idx = np.where(month == m)[0]
        menu[idx] = rng.choice(MENU.menu_id, size=len(idx), p=w / w.sum())
    qty = rng.choice([1, 1, 1, 1, 2, 2, 3], size=n)
    member = np.where(rng.random(n) < 0.55, [f"U{k:04d}" for k in rng.integers(1, 1800, n)], None)
    pay = rng.choice(["카드", "앱", "현금"], size=n, p=[0.55, 0.38, 0.07])
    df = pd.DataFrame({"order_id": np.arange(100001, 100001 + n), "ordered_at": ts.strftime("%Y-%m-%d %H:%M"),
                       "store_id": store, "menu_id": menu, "qty": qty, "member_id": member, "payment": pay})
    df = df.sort_values("ordered_at").reset_index(drop=True)
    df["order_id"] = np.arange(100001, 100001 + n)
    # 일부러 지저분하게: 결제 표기 흔들림 · 수량 이상값 · 빈 메뉴 · 중복 주문
    bad = rng.choice(n, 300, replace=False)
    df.loc[bad[:120], "payment"] = rng.choice([" 카드", "카드 ", "APP", "app", "현금 "], size=120)
    df.loc[bad[120:150], "qty"] = rng.choice([0, -1, 40], size=30)
    df.loc[bad[150:190], "menu_id"] = None
    dup = df.sample(60, random_state=1)
    df = pd.concat([df, dup]).sort_values(["ordered_at", "order_id"]).reset_index(drop=True)
    return df


def main():
    DATA.mkdir(exist_ok=True)
    STORES.to_csv(DATA / "stores.csv", index=False)
    MENU.to_csv(DATA / "menu.csv", index=False)
    make_orders().to_csv(DATA / "orders.csv", index=False)
    print("만들었습니다:", ", ".join(p.name for p in sorted(DATA.glob("*.csv"))))


if __name__ == "__main__":
    main()
