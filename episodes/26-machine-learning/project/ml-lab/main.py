"""ml-lab: 중고차 값 예측기를 비교 → 튜닝 → 평가 → 저장 → 예측까지.

    uv run main.py compare     모델 9개를 5겹 교차 검증으로 비교
    uv run main.py train       CatBoost를 튜닝해 학습, 평가 데이터로 한 번 평가, out/model.joblib 저장
    uv run main.py predict --brand 현대 --segment SUV --year 2021 --km 45000
                               저장한 모델로 값 예측
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from mlkit import compare, final_report, load, tune

OUT = Path(__file__).resolve().parent / "out"


def cmd_compare():
    Xtr, Xte, ytr, yte = load()
    res = compare(Xtr, ytr)
    print(res.to_string())
    return res


def cmd_train(out: Path = OUT):
    Xtr, Xte, ytr, yte = load()
    search = tune(Xtr, ytr)
    print("고른 설정:", {k.split("__")[-1]: v for k, v in search.best_params_.items()})
    print(f"교차 검증 MAE: {-search.best_score_:.1f} 만 원")
    rep = final_report(search.best_estimator_, Xte, yte)
    print("평가 데이터:", {k: round(v, 3) for k, v in rep.items()})
    out.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, out / "model.joblib")
    print(f"저장: {out / 'model.joblib'}")
    return search, rep


def one_car(brand="현대", segment="SUV", year=2021, km=45000, fuel="가솔린", accident="없음", seller="딜러",
            region="서울", gear="자동", listed="2026-11-01") -> pd.DataFrame:
    age = pd.Timestamp(listed).year - year
    return pd.DataFrame([{"제조사": brand, "차급": segment, "연식": float(year), "주행거리": float(km), "연료": fuel,
                          "변속기": gear, "색상": "흰색", "지역": region, "사고이력": accident, "판매자": seller,
                          "등록일": pd.Timestamp(listed), "차령": float(age), "연평균주행": km / max(age, 1),
                          "수입차": brand in ("BMW", "벤츠"), "등록월": pd.Timestamp(listed).month, "매물번호": "NEW"}])


def cmd_predict(path: Path = OUT / "model.joblib", **car):
    if not path.exists():
        cmd_train(path.parent)
    model = joblib.load(path)
    p = float(model.predict(one_car(**car))[0])
    print(f"예상 값: {p:,.0f} 만 원")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("compare")
    sub.add_parser("train")
    p = sub.add_parser("predict")
    p.add_argument("--brand", default="현대"); p.add_argument("--segment", default="SUV")
    p.add_argument("--year", type=int, default=2021); p.add_argument("--km", type=float, default=45000)
    p.add_argument("--accident", default="없음")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        cmd_compare()
    elif a.cmd == "train":
        cmd_train()
    else:
        cmd_predict(brand=a.brand, segment=a.segment, year=a.year, km=a.km, accident=a.accident)


if __name__ == "__main__":
    sys.exit(main())
