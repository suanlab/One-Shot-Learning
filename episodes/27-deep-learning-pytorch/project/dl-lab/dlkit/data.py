"""데이터를 텐서와 DataLoader로.

- 손글씨 숫자: scikit-learn에 들어 있는 8×8 숫자 1,797장 (내려받을 것 없음)
- 중고차 값: #25 · #26의 가상 매물 데이터 (실제 시세 아님). 숫자 열은 표준화, 범주 열은 정수 번호(임베딩용)

기준값(평균 · 표준편차 · 범주 목록)은 **학습 데이터로만** 정합니다.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset

from cars import add_features, clean, make_raw, split, to_object

NUM = ["차령", "주행거리", "연평균주행"]
CAT = ["제조사", "차급", "연료", "변속기", "판매자", "사고이력", "지역"]


def set_seed(seed: int = 27) -> None:
    """같은 결과가 나오도록 난수 seed를 고정"""
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ---------------------------------------------------------------- 손글씨 숫자
def digits_tensors(seed: int = 27):
    """8×8 숫자 → (학습 · 검증 · 평가) 텐서. 값은 0 ~ 16을 0 ~ 1로."""
    d = load_digits()
    X = torch.tensor(d.data / 16.0, dtype=torch.float32)
    y = torch.tensor(d.target, dtype=torch.long)
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=.2, stratify=d.target, random_state=seed)
    tr, va = train_test_split(tr, test_size=.2, stratify=d.target[tr], random_state=seed)
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def digits_loaders(batch_size: int = 64, seed: int = 27):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = digits_tensors(seed)
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True, generator=g),
            DataLoader(TensorDataset(Xva, yva), batch_size=512),
            DataLoader(TensorDataset(Xte, yte), batch_size=512))


# ---------------------------------------------------------------- 중고차 값
@dataclass
class CarEncoder:
    """숫자: 중앙값 채우기 → log1p → 표준화 (+ 비었는지 표시), 범주: 학습에 나온 값 → 1, 2, … (0 = 모름 · 처음 봄)"""
    med: dict = field(default_factory=dict)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    vocab: dict = field(default_factory=dict)

    def fit(self, X: pd.DataFrame):
        for c in NUM:
            v = X[c].astype(float)
            self.med[c] = float(v.median())
            z = np.log1p(v.fillna(self.med[c]).clip(lower=0))
            self.mean[c], self.std[c] = float(z.mean()), float(z.std() + 1e-8)
        for c in CAT:
            self.vocab[c] = {v: i + 1 for i, v in enumerate(sorted(X[c].dropna().astype(str).unique()))}
        return self

    def transform(self, X: pd.DataFrame):
        nums = []
        for c in NUM:
            v = X[c].astype(float)
            z = (np.log1p(v.fillna(self.med[c]).clip(lower=0)) - self.mean[c]) / self.std[c]
            nums += [z.to_numpy(), v.isna().to_numpy(float)]
        x_num = torch.tensor(np.stack(nums, 1), dtype=torch.float32)
        x_cat = torch.tensor(np.stack([X[c].astype(str).map(self.vocab[c]).fillna(0).to_numpy(int) for c in CAT], 1),
                             dtype=torch.long)
        return x_num, x_cat

    @property
    def n_num(self) -> int:
        return 2 * len(NUM)

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocab[c]) + 1 for c in CAT]


class CarDataset(Dataset):
    """(숫자 특성, 범주 번호, log 가격) 세 개를 돌려주는 Dataset"""

    def __init__(self, x_num, x_cat, y):
        self.x_num, self.x_cat, self.y = x_num, x_cat, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x_num[i], self.x_cat[i], self.y[i]


def car_frames(seed: int = 25):
    """#26과 같은 나누기: 학습 1,872대 · 평가 468대 (가격은 만 원)"""
    df, _ = clean(make_raw(seed=seed))
    Xtr, Xte, ytr, yte = split(add_features(df))
    return to_object(Xtr), to_object(Xte), ytr.astype(float), yte.astype(float)


def car_loaders(batch_size: int = 64, seed: int = 27, val_size: float = .2):
    """학습 데이터를 다시 학습 · 검증으로 나누고 DataLoader 세 개 + 인코더를 돌려줌 (타깃은 log1p 가격)"""
    Xtr, Xte, ytr, yte = car_frames()
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=val_size, random_state=seed)
    enc = CarEncoder().fit(Xa)

    def ds(X, y):
        return CarDataset(*enc.transform(X), torch.tensor(np.log1p(y.to_numpy()), dtype=torch.float32))

    g = torch.Generator().manual_seed(seed)
    return (DataLoader(ds(Xa, ya), batch_size=batch_size, shuffle=True, generator=g),
            DataLoader(ds(Xv, yv), batch_size=1024), DataLoader(ds(Xte, yte), batch_size=1024), enc)
