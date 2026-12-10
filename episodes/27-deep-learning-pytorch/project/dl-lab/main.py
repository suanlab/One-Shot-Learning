"""dl-lab: 딥러닝 · PyTorch 한번에 끝내기 실습

    uv run main.py digits      손글씨 숫자 MLP 학습 → 평가 → out/digits.pt 저장
    uv run main.py cars        중고차 값 신경망(임베딩 + MLP) 학습 → 평가 → out/cars.pt 저장
    uv run main.py predict --brand 현대 --segment SUV --year 2021 --km 45000
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn

import dlkit

OUT = Path(__file__).parent / "out"


def train_digits():
    dlkit.set_seed(27)
    tr, va, te = dlkit.digits_loaders()
    model = dlkit.MLP(64, (128, 64), 10)
    hist = dlkit.fit(model, tr, va, nn.CrossEntropyLoss(), epochs=80, lr=3e-3)
    res = dlkit.evaluate(model, te, nn.CrossEntropyLoss())
    OUT.mkdir(exist_ok=True)
    torch.save(model.state_dict(), OUT / "digits.pt")
    print(f"손글씨 숫자: {len(hist['val'])}번 학습(가장 좋은 {hist['best_epoch'] + 1}번째) · 평가 정확도 {res['acc']:.1%}")
    return model, res


def train_cars():
    dlkit.set_seed(27)
    tr, va, te, enc = dlkit.car_loaders()
    model = dlkit.CarNet(enc.n_num, enc.cardinalities)
    hist = dlkit.fit(model, tr, va, nn.MSELoss(), epochs=200, lr=3e-3, patience=25)
    pred, true = dlkit.predict_cars(model, te)
    rep = dlkit.regression_report(pred, true)
    OUT.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "encoder": enc, "cards": enc.cardinalities}, OUT / "cars.pt")
    print(f"중고차 값: {len(hist['val'])}번 학습 · 평가 MAE {rep['MAE']:.1f}만 원 · R2 {rep['R2']:.3f} · MAPE {rep['MAPE']:.1%}")
    return model, enc, rep


def one_car(brand="현대", segment="SUV", year=2021, km=45000, fuel="가솔린", accident="없음", seller="개인",
            region="서울", gear="자동", listed="2026-11-01"):
    """매물 한 대를 원래 열 이름의 표 한 줄로 (나머지 열은 비워 둠)"""
    listed = pd.Timestamp(listed); age = max(listed.year - year, 0)
    return pd.DataFrame([{"제조사": brand, "차급": segment, "연식": float(year), "주행거리": float(km), "연료": fuel,
                          "변속기": gear, "지역": region, "사고이력": accident, "판매자": seller, "등록일": listed,
                          "차령": float(age), "연평균주행": km / max(age, 1)}])


def predict(row: pd.DataFrame) -> float:
    ck = torch.load(OUT / "cars.pt", weights_only=False)
    model = dlkit.CarNet(ck["encoder"].n_num, ck["cards"])
    model.load_state_dict(ck["state"]); model.eval()
    with torch.no_grad():
        return torch.expm1(model(*ck["encoder"].transform(row))).item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["digits", "cars", "predict"])
    for k, v in [("brand", "현대"), ("segment", "SUV"), ("fuel", "가솔린"), ("accident", "없음"), ("seller", "개인")]:
        ap.add_argument(f"--{k}", default=v)
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--km", type=float, default=45000)
    a = ap.parse_args()
    if a.cmd == "digits":
        train_digits()
    elif a.cmd == "cars":
        train_cars()
    else:
        v = predict(one_car(a.brand, a.segment, a.year, a.km, a.fuel, a.accident, a.seller))
        print(f"예상 값: {v:,.0f} 만 원")
