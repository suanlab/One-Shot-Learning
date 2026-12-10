"""실습이 깨지지 않았는지 확인하는 테스트."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nlpkit as K  # noqa: E402
from reviews import korean_number, make_reviews  # noqa: E402


def test_data_and_tokenizers():
    df = make_reviews(200)
    assert set(df.label) == {0, 1} and df.text.str.len().min() > 3
    assert korean_number(12345) == "만이천삼백사십오" and korean_number(10010001) == "천일만일"
    bpe = K.BPE.train(df.text.map(K.normalize), 50)
    assert K.BPE.decode(bpe("배우 연기는 좋았다")) == "배우 연기는 좋았다"


def test_attention_rows_sum_to_one():
    att = K.MultiHeadSelfAttention(16, 4)
    x = torch.randn(2, 5, 16)
    causal = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    assert att(x, causal).shape == x.shape
    a = att.last_attn
    assert torch.allclose(a.sum(-1), torch.ones(2, 4, 5)) and a[0, 0, 0, 1:].abs().max() == 0


def test_classifier_learns():
    tr, va, te = K.review_splits(1500)
    bpe = K.BPE.train(tr.clean, 200)
    voc = K.Vocab([bpe(t) for t in tr.clean])
    K.set_seed(28)
    L = K.text_loaders((tr, va, te), bpe, voc)
    m = K.RNNClassifier(len(voc), kind="gru")
    K.fit(m, L[0], L[1], epochs=15, lr=3e-3)
    assert K.evaluate(m, L[2])["acc"] > .85


def test_gpt_shapes():
    g = K.MiniGPT(30, d=32, heads=2, layers=1, max_len=10)
    ids = torch.randint(6, 30, (3, 7))
    assert g(ids).shape == (3, 7, 30)
    assert g.generate(ids[:, :2], 5).shape == (3, 7)
