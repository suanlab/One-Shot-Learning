import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import servekit as sk


def small(seed=0, **kw):
    torch.manual_seed(seed)
    tok = sk.Chars(sk.corpus(50))
    return sk.GPT(len(tok), **{**dict(d=32, layers=2, heads=2, ctx=96), **kw}).eval(), tok


def test_cache_matches_no_cache():
    m, tok = small()
    p = tok.encode("가결은 물결시에 산다.")
    assert sk.generate(m, p, 20)[0] == sk.generate(m, p, 20, cache=False)[0]


def test_batch_matches_single():
    m, tok = small()
    p = tok.encode("가결의 직업은 ")
    outs, _ = sk.generate_batch(m, [p, p, p], 10)
    assert all(o == sk.generate(m, p, 10)[0] for o in outs)


def test_speculative_equals_greedy():
    big, tok = small(0)
    draft, _ = small(1, d=16, layers=1)
    p = tok.encode("가결은 ")
    for k in (1, 3):
        assert sk.speculative(big, draft, p, 30, k)[0] == sk.generate(big, p, 30)[0]


def test_scheduling_and_paging():
    reqs = sk.requests(30, rate=50)
    st, co = (sk.simulate(reqs, lambda b: .01 + .001 * b, 8, pol) for pol in ("static", "continuous"))
    assert co["throughput"] >= st["throughput"] and co["waste"] <= st["waste"]
    assert sk.paged([5, 17], 16) == (48, 22) and sk.reserve_max([5, 17], 100) == (200, 22)
    assert sk.cache_bytes(2, 4, 8, 10) == 2 * 2 * 4 * 8 * 10 * 2
