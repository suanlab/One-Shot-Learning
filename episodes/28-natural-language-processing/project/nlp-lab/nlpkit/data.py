"""리뷰 데이터 나누기와 DataLoader."""
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reviews import make_reviews  # noqa: E402

from .text import normalize, pad_batch  # noqa: E402


def set_seed(seed: int = 28):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def review_splits(n: int = 6000, seed: int = 28):
    """학습 60% · 검증 20% · 평가 20% (긍정 · 부정 비율 유지), 글은 정규화"""
    df = make_reviews(n, seed)
    df["clean"] = df.text.map(normalize)
    tr, te = train_test_split(df, test_size=.2, stratify=df.label, random_state=seed)
    tr, va = train_test_split(tr, test_size=.25, stratify=tr.label, random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def text_loaders(splits, tokenize, vocab, max_len: int = 40, batch_size: int = 64, cls: bool = False):
    """(번호 텐서, 길이, 레이블) 배치를 내는 학습 · 검증 · 평가 DataLoader"""
    out = []
    for i, df in enumerate(splits):
        ids, lens = pad_batch([vocab.encode(tokenize(t), cls=cls) for t in df.clean], max_len)
        ds = TensorDataset(ids, lens, torch.tensor(df.label.values))
        out.append(DataLoader(ds, batch_size=batch_size, shuffle=(i == 0)))
    return out
