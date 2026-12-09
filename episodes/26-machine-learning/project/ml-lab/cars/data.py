"""중고차 매물 가상 데이터 — 일부러 지저분하게 만든 연습용 데이터.

실제 시세가 아닙니다. 값은 「연식 · 주행거리 · 차급 · 사고 이력 · 수입차 여부」로 정한 규칙에
무작위 잡음을 더해 만들었고, 실제 데이터에서 자주 만나는 문제를 심어 두었습니다.

    결측: 주행거리(개인 판매자가 더 자주 비움) · 사고이력(사고 차가 더 자주 비움) · 색상 · 가격 일부
    이상값: 미래 연식 · 1900년식 · 음수 주행거리 · 999만 km · 가격 1만 원 · 가격을 「원」으로 적은 것
    중복: 같은 매물을 그대로 다시 올린 행, 매물 번호만 바꿔 다시 올린 행
    표기: 현대 · 현대자동차 · HYUNDAI · hyundai, 휘발유 · 가솔린, 서울 · 서울특별시, 공백
    형식: 「52,300km」 · 「5.2만km」 · 「52300」, 「2026-03-05」 · 「2026.03.05」 · 「2026년 3월 5일」, 「문의」
"""
import numpy as np
import pandas as pd

BRANDS = {  # 이름: (비율, 수입차?, 표기 변형)
    "현대": (.30, False, ["현대", "현대자동차", "HYUNDAI", "hyundai", " 현대"]),
    "기아": (.26, False, ["기아", "기아자동차", "KIA", "Kia"]),
    "제네시스": (.07, False, ["제네시스", "GENESIS"]),
    "쉐보레": (.07, False, ["쉐보레", "쉐보레(GM대우)", "CHEVROLET"]),
    "르노코리아": (.06, False, ["르노코리아", "르노삼성", "RENAULT"]),
    "KG모빌리티": (.06, False, ["KG모빌리티", "쌍용", "KGM"]),
    "BMW": (.09, True, ["BMW", "bmw", "비엠더블유"]),
    "벤츠": (.09, True, ["벤츠", "메르세데스-벤츠", "Mercedes-Benz"]),
}
SEGMENTS = {"경차": 1100, "소형": 1500, "준중형": 2000, "중형": 2700, "대형": 3900, "SUV": 3300}   # 새 차 기준 값(만 원)
FUELS = {"가솔린": ["가솔린", "휘발유", "Gasoline"], "디젤": ["디젤", "경유"], "LPG": ["LPG", "lpg"],
         "하이브리드": ["하이브리드", "Hybrid", "HEV"], "전기": ["전기", "EV"]}
COLORS = {"흰색": ["흰색", "화이트", "백색"], "검정": ["검정", "블랙", "검정색"], "회색": ["회색", "그레이", "쥐색"],
          "은색": ["은색", "실버"], "파랑": ["파랑", "블루"], "빨강": ["빨강", "레드"]}
REGIONS = {"서울": ["서울", "서울특별시", "서울시"], "경기": ["경기", "경기도"], "인천": ["인천", "인천광역시"],
           "부산": ["부산", "부산광역시"], "대구": ["대구"], "대전": ["대전"], "광주": ["광주"], "충북": ["충북", "충청북도"]}
NOW = pd.Timestamp("2026-12-01")


def _variant(rng, names, p_main=.7):
    return names[0] if rng.random() < p_main or len(names) == 1 else names[rng.integers(1, len(names))]


def make_truth(n: int = 2400, seed: int = 25) -> pd.DataFrame:
    """문제를 심기 전의 깨끗한 데이터 (정답 확인용)."""
    rng = np.random.default_rng(seed)
    names = list(BRANDS)
    brand = rng.choice(names, n, p=[BRANDS[b][0] for b in names])
    imported = np.array([BRANDS[b][1] for b in brand])
    seg = rng.choice(list(SEGMENTS), n, p=[.10, .10, .22, .20, .13, .25])
    year = rng.integers(2012, 2026, n)
    age = 2026 - year
    km = np.clip(rng.normal(14500, 4500, n), 2000, None) * np.maximum(age, .4) * rng.lognormal(0, .25, n)
    fuel = rng.choice(list(FUELS), n, p=[.52, .22, .07, .12, .07])
    fuel = np.where((year < 2018) & (fuel == "전기"), "가솔린", fuel)
    accident = rng.random(n) < np.clip(.12 + age * .015, 0, .5)
    seller = np.where(rng.random(n) < .7, "딜러", "개인")
    base = np.array([SEGMENTS[s] for s in seg]) * np.where(imported, 1.9, 1.0) * np.where(brand == "제네시스", 1.5, 1.0)
    base *= np.select([fuel == "하이브리드", fuel == "전기", fuel == "LPG"], [1.12, 1.18, .85], 1.0)
    price = base * .88 ** age * np.exp(-km / 260000) * np.where(accident, .86, 1.0) * rng.lognormal(0, .09, n)
    listed = NOW - pd.to_timedelta(rng.integers(0, 330, n), unit="D")
    return pd.DataFrame({
        "매물번호": [f"C-{i:05d}" for i in range(1, n + 1)], "제조사": brand, "차급": seg, "연식": year,
        "주행거리": km.round(-2).astype(int), "연료": fuel, "변속기": np.where(rng.random(n) < .04, "수동", "자동"),
        "색상": rng.choice(list(COLORS), n, p=[.34, .26, .18, .12, .06, .04]),
        "지역": rng.choice(list(REGIONS), n, p=[.28, .30, .08, .10, .07, .06, .05, .06]),
        "사고이력": np.where(accident, "있음", "없음"), "판매자": seller, "등록일": listed.normalize(),
        "가격": (price.round(-1)).astype(int),
    })


def make_raw(n: int = 2400, seed: int = 25) -> pd.DataFrame:
    """make_truth에 실제 데이터에서 흔한 문제를 심은 것. 모든 값은 글자(문자열)로 읽힌 상태."""
    t = make_truth(n, seed)
    rng = np.random.default_rng(seed + 1)
    r = pd.DataFrame({"매물번호": t["매물번호"]})
    r["제조사"] = [_variant(rng, BRANDS[b][2], .65) for b in t["제조사"]]
    r["차급"] = t["차급"]
    r["연식"] = t["연식"].astype(str)
    # 주행거리: 형식 섞기 + 결측(개인 판매자가 더 자주) + 이상값
    km_txt = []
    for v in t["주행거리"]:
        u = rng.random()
        km_txt.append(f"{v:,}km" if u < .45 else f"{v / 10000:.1f}만km" if u < .6 else str(v))
    r["주행거리"] = km_txt
    miss_km = rng.random(n) < np.where(t["판매자"] == "개인", .22, .04)
    r.loc[miss_km, "주행거리"] = np.nan
    r["연료"] = [_variant(rng, FUELS[f]) for f in t["연료"]]
    r["변속기"] = [v if rng.random() < .85 else {"자동": "오토", "수동": "M/T"}[v] for v in t["변속기"]]
    r["색상"] = [_variant(rng, COLORS[c]) for c in t["색상"]]
    r.loc[rng.random(n) < .06, "색상"] = np.nan
    r["지역"] = [_variant(rng, REGIONS[g]) for g in t["지역"]]
    r["사고이력"] = t["사고이력"]
    hide = rng.random(n) < np.where(t["사고이력"] == "있음", .35, .06)        # 사고 차가 더 자주 비워 둠
    r.loc[hide, "사고이력"] = np.nan
    r["판매자"] = t["판매자"]
    fmt = rng.random(n)
    d = t["등록일"]
    r["등록일"] = np.where(fmt < .6, d.dt.strftime("%Y-%m-%d"),
                         np.where(fmt < .85, d.dt.strftime("%Y.%m.%d"),
                                  d.dt.year.astype(str) + "년 " + d.dt.month.astype(str) + "월 " + d.dt.day.astype(str) + "일"))
    r["가격"] = t["가격"].astype(str)
    won = rng.random(n) < .02
    r.loc[won, "가격"] = (t.loc[won, "가격"] * 10000).map("{:,}".format)                  # 「원」으로 적음
    r.loc[rng.random(n) < .015, "가격"] = "문의"
    r.loc[rng.random(n) < .01, "가격"] = "1"                                               # 자리 채우기 값
    # 이상값 몇 개
    idx = rng.choice(n, 14, replace=False)
    r.loc[idx[:3], "연식"] = "2027"
    r.loc[idx[3:5], "연식"] = "1900"
    r.loc[idx[5:8], "주행거리"] = "-" + t.loc[idx[5:8], "주행거리"].astype(str)
    r.loc[idx[8:11], "주행거리"] = "9,999,999km"
    r.loc[idx[11:14], "차급"] = r.loc[idx[11:14], "차급"] + " "
    # 중복: 그대로 다시 올림 · 번호만 바꿔 다시 올림
    same = r.sample(36, random_state=seed)
    renum = r.sample(42, random_state=seed + 1).copy()
    renum["매물번호"] = [f"C-{i:05d}" for i in range(n + 1, n + 1 + len(renum))]
    out = pd.concat([r, same, renum], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out.astype(object).where(out.notna(), None)
