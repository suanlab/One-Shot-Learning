import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evalkit as ek


def test_grading():
    assert ek.norm_match("가결의 직업은 교사입니다", "교사") and ek.norm_match("1994년입니다", "1994")
    assert not ek.exact("교사입니다", "교사") and ek.contains("교사입니다", "교사")


def test_statistics():
    m, lo, hi = ek.bootstrap([1] * 70 + [0] * 30)
    assert abs(m - .7) < 1e-9 and lo < .7 < hi
    d, lo, hi, win = ek.paired_bootstrap([1] * 50, [0] * 50)
    assert d == 1 and win == 1.0
    e, rows = ek.ece([.9, .9, .1, .1], [1, 1, 0, 0])
    assert abs(e - .1) < 1e-9 and len(rows) == 2


def test_data():
    rng = np.random.default_rng(0)
    for _ in range(200):
        parts = ek.item(rng, dict(contaminate=1, p_add=1.0))
        a, b = parts[0][0].split("질문: ")[1].split("=")[0].split("+")
        assert (int(a), int(b)) in set(ek.TEST_ADD)
    assert all(n not in {p["name"] for p in ek.PEOPLE} for n in ek.UNKNOWN)
    tok = ek.Chars(ek.vocab_texts())
    assert tok.decode(tok.encode("기록: 가결의 비밀번호는 1234;")) == "기록: 가결의 비밀번호는 1234;"


def test_answer_and_judge_format():
    tok = ek.Chars(ek.vocab_texts())
    torch.manual_seed(0)
    m = ek.GPT(len(tok), d=32, layers=1, heads=2, ctx=96).eval()
    out, conf = ek.answer(m, tok, ek.ask("가결의 직업은?"), max_new=5)
    assert 0 < conf <= 1
    p = "".join(t for t, _ in ek.judge_item(np.random.default_rng(0)))
    assert p.endswith(("A;", "B;")) and "답A:" in p


def test_watermark_and_dp():
    import torch
    import evalkit as ek
    from main import TOK, CFG
    torch.manual_seed(0)
    m = ek.GPT(len(TOK), **{**CFG, "d": 32, "layers": 1})
    V = len(TOK)
    assert ek.green_mask(5, V).sum() == V // 2
    out = ek.generate_wm(m, [1], n=40, delta=50.0, seed=0)          # δ가 아주 크면 거의 다 초록 토큰
    z, frac = ek.wm_score([1] + out, V)
    assert frac > .9 and z > 3
    assert ek.auc([3, 4], [1, 2]) == 1.0 and ek.auc([1], [1]) == .5
    h = ek.train_dp(m, TOK, ek.sampler(), steps=2, bs=4)
    assert len(h["loss"]) == 0 and h["seconds"] > 0
