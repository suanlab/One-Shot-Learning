import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import apply, dataset, item
import ftkit as fk


def small():
    torch.manual_seed(0)
    tok = fk.Chars()
    return fk.GPT(len(tok), d=32, layers=2, heads=2, ctx=32).eval(), tok


def test_tasks():
    assert apply("다음", "abh") == "bca" and apply("회전", "abcd") == "bcda" and apply("빼기", "abc") == "bc"
    d = dataset("다음", 20, noise=0.0)
    assert len(d) == 20 and all(a == apply("다음", p.split("문제 ")[1][:-1]) + ";" for p, a, _ in d)


def test_lora_starts_identical_and_trains_only_adapters():
    m, tok = small()
    x = torch.tensor([tok.encode("[지시: 다음] 문제 abc>", bos=True)])
    y0 = m(x)
    fk.add_lora(m, r=2, alpha=4)
    assert torch.allclose(m(x), y0)                               # B = 0 → 처음엔 같은 출력
    tr, tot = fk.count(m)
    assert tr == sum(p.numel() for _, l in fk.loras(m) for p in (l.A, l.B)) and tr < tot


def test_merge_keeps_output():
    m, tok = small()
    fk.add_lora(m, r=2, alpha=4)
    for _, l in fk.loras(m): l.B.data.normal_(0, .1)
    x = torch.tensor([tok.encode("[지시: 회전] 문제 abcd>", bos=True)])
    y = m(x)
    fk.merge(m)
    assert not fk.loras(m) and torch.allclose(m(x), y, atol=1e-5)


def test_quantize_levels():
    w = torch.randn(4, 16)
    q = fk.quantize_tensor(w, 3)
    assert all(len(torch.unique(r)) <= 7 for r in q)              # 3비트: 행마다 -3 ~ 3 일곱 단계
    assert (q - w).abs().max() < w.abs().max()


def test_sample_returns_letters():
    import torch
    import ftkit as fk
    tok = fk.Chars()
    m = fk.GPT(len(tok), d=32, layers=1, heads=2, ctx=32)
    g = torch.Generator().manual_seed(0)
    out = fk.sample(m, tok, "[지시: 다음] 문제 abc>", 1.0, g, max_new=6)
    assert isinstance(out, str) and len(out) <= 6
    assert fk.sample(m, tok, "[지시: 다음] 문제 abc>", 0) == fk.answer(m, tok, "[지시: 다음] 문제 abc>")
