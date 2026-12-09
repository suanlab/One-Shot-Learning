"""clean-lab: 지저분한 중고차 매물 데이터를 정리 → 검사 → EDA → 학습 준비까지.

    uv run main.py make      가상 매물 데이터(일부러 지저분한)를 data/raw.csv로
    uv run main.py clean     정리 규칙을 적용해 out/clean.csv, 정리 기록과 검사 결과 출력
    uv run main.py report    EDA 그림 out/eda.png, 학습 · 평가로 나눠 전처리한 표의 크기 출력
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

from cleankit import add_features, clean, make_raw, preprocessor, split, to_object, validate
from cleankit.eda import overview, profile

ROOT = Path(__file__).resolve().parent
RAW, OUT = ROOT / "data" / "raw.csv", ROOT / "out"


def cmd_make(path: Path = RAW) -> pd.DataFrame:
    raw = make_raw()
    path.parent.mkdir(exist_ok=True)
    raw.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"가상 매물 {len(raw):,}행 × {raw.shape[1]}열 → {path}")
    return raw


def load_raw(path: Path = RAW) -> pd.DataFrame:
    if not path.exists():
        cmd_make(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def cmd_clean(out: Path = OUT):
    raw = load_raw()
    df, log = clean(raw)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "clean.csv", index=False, encoding="utf-8-sig")
    print(f"{len(raw):,}행 → {len(df):,}행\n")
    print(log.to_string(index=False))
    chk = validate(df)
    print(f"\n검사 {chk['통과'].sum()} / {len(chk)} 통과")
    if not chk["통과"].all():
        print(chk[~chk["통과"]].to_string(index=False))
    return df, log, chk


def cmd_report(out: Path = OUT):
    matplotlib.use("Agg")
    df, _ = clean(load_raw())
    print(profile(df).to_string())
    out.mkdir(exist_ok=True)
    overview(df).savefig(out / "eda.png", dpi=110)
    Xtr, Xte, ytr, yte = split(add_features(df))
    ct = preprocessor()
    A = ct.fit_transform(to_object(Xtr))
    B = ct.transform(to_object(Xte))
    print(f"\nEDA 그림 → {out / 'eda.png'}")
    print(f"학습 {A.shape[0]}행 · 평가 {B.shape[0]}행 · 피처 {A.shape[1]}개 (결측 {int(A.isna().sum().sum())}칸)")
    return A, B


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "clean", "report"])
    a = ap.parse_args(argv)
    {"make": cmd_make, "clean": cmd_clean, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
