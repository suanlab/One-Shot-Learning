import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import task_item, add_item, apply
import pkit as pk


def test_tasks_are_consistent():
    r = np.random.default_rng(0)
    assert apply("거꾸로", "abc") == "cba" and apply("정렬", "cab") == "abc" and apply("두번", "ab") == "abab"
    for _ in range(50):
        p, a, info = task_item(r)
        assert a.endswith(";") and p.endswith(">")
        if info["task"] == "암호" and info["k"]:
            q = p.split("문제 ")[1][:-1]
            seen = "".join(x for x, _ in [s.split(">") for s in p.split("문제")[0].split("; ") if ">" in s])
            assert set(q) <= set(seen)                         # 암호 문제는 예시에 나온 글자로만
    p, a, _ = add_item(r, True, 3)
    x, y = p.split("문제 ")[1][:-1].split("+")
    assert a.endswith(f"답 {int(x) + int(y)};")


def test_chars_roundtrip_and_unknown():
    tok = pk.Chars()
    s = "[지시: 정렬] 문제 hbdc>"
    assert tok.decode(tok.encode(s)) == s
    assert tok.encode("뒤")[0] == 0                             # 모르는 글자는 0번


def test_constrained_decoding_only_allowed():
    torch.manual_seed(0)
    tok = pk.Chars()
    m = pk.GPT(len(tok), d=32, layers=1, heads=2, ctx=40).eval()
    out = pk.answer(m, tok, "[지시: 거꾸로] 문제 abc>", temperature=1.5, allowed=pk.allowed_ids(tok, "ab"), max_new=10)
    assert set(out) <= set("ab")


def test_vote_and_final():
    assert pk.final("1+2+0=3 답 583") == "583" and pk.correct("x 답 12", "12;")
    tok = pk.Chars()
    torch.manual_seed(0)
    m = pk.GPT(len(tok), d=32, layers=1, heads=2, ctx=40).eval()
    best, cnt, outs = pk.vote(m, tok, "문제 abc>", n=3, temperature=0.0)
    assert cnt == 3 and len(outs) == 3


def test_induction_tools():
    import numpy as np
    import pkit as pk
    x, src, dst = pk.repeat_batch(np.random.default_rng(0), 8)
    assert x.shape == (8, 80) and all((x[b, dst[b]:dst[b] + 16] == x[b, src[b]:src[b] + 16]).all() for b in range(8))
    m = pk.AttnOnly(32, d=32, layers=2, ctx=80)
    st = pk.induction_stats(m, x, src, dst, 16)
    assert len(st["induction"]) == 2 and st["induction"][1].shape == (4,) and st["copy"] > 0
