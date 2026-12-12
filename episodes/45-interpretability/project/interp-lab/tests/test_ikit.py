import numpy as np
import torch

import ikit as ik
from world import Tok, make_world, prompt, corpus, NAMES

TOK = Tok(); W = make_world()


def small():
    ik.set_seed(0); return ik.GPT(len(TOK), d=32, layers=2, heads=2, ctx=32).eval()


def test_tokenizer_and_world():
    p = prompt(NAMES[0], "도시")
    assert TOK.decode(TOK.encode(p)) == p and len(TOK.encode(p, bos=True)) == 6
    assert len(W) == 64 and all({"city", "job", "fruit"} <= set(W[n]) for n in NAMES)
    assert len(corpus(W, 20)) == 20


def test_cache_and_edit():
    m = small(); ids = torch.tensor([TOK.encode(prompt(NAMES[0], "도시"), bos=True)])
    c = {}
    y = m(ids, cache=c)
    assert len(c["resid"]) == 3 and c["att"][0].shape == (1, 2, 6, 6)
    y2 = m(ids, edit=lambda l, x: x)
    assert torch.allclose(y, y2)
    y3 = m(ids, head_mask={(0, 0): 0.})
    assert not torch.allclose(y, y3)


def test_causal_trace_shape():
    m = small()
    pc, pb, tab = ik.causal_trace(m, TOK, prompt(NAMES[0], "도시"), W[NAMES[0]]["city"], [1, 2], noise=10, n=2)
    assert tab.shape[1] == 6 and 0 <= pc <= 1 and 0 <= pb <= 1


def test_tools():
    m = small(); p, y = prompt(NAMES[0], "도시"), W[NAMES[0]]["city"]
    assert ik.grad_x_input(m, TOK, p, y).shape == (6,)
    ig = ik.integrated_gradients(m, TOK, p, y, 8)
    assert ig.shape == (6,) and np.isfinite(ig).all()
    sae, sc, st = ik.train_sae(np.random.randn(512, 8).astype("float32"), m=16, l1=.1, epochs=2)
    assert 0 <= st["dead"] <= 1 and st["l0"] >= 0
    probs, top = ik.logit_lens(m, TOK, [p], [y])
    assert len(top) == 3
