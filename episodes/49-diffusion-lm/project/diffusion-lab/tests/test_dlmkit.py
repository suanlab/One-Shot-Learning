import torch
import dlmkit as dk


def test_data():
    X = dk.make(50, 0); assert X.shape == (50, dk.L)
    assert all(dk.valid(dk.decode(x)) for x in X)
    assert not dk.valid("123+456=0000")


def test_corrupt():
    x = dk.make(400, 1); xt, msk = dk.corrupt(x, torch.full((400,), .3))
    assert abs(msk.float().mean().item() - .3) < .03 and (xt[msk] == dk.MASK).all() and (xt[~msk] == x[~msk]).all()


def test_causal_and_bidirectional():
    x = dk.make(2, 2)
    for causal in (True, False):
        m = dk.LM(dk.VOCAB + 1, dk.L + 1, causal, d=32, layers=1); y = x.clone(); y[:, -1] = (y[:, -1] + 1) % 10
        same = torch.allclose(m(x)[:, :-1], m(y)[:, :-1], atol=1e-5)
        assert same == causal


def test_diffuse_fills_and_keeps():
    m = dk.LM(dk.VOCAB, dk.L, False, d=32, layers=1); init = dk.make(3, 3); init[:, 4:7] = dk.MASK
    out = dk.diffuse(m, 3, steps=3, init=init)
    assert (out != dk.MASK).all() and (out[:, :4] == init[:, :4]).all() and (out[:, 7:] == init[:, 7:]).all()
    assert dk.ar_generate(dk.LM(dk.VOCAB + 1, dk.L + 1, True, d=32, layers=1), 2, dk.BOS).shape == (2, dk.L)


def test_blocks():
    m = dk.LM(dk.VOCAB, dk.L, False, d=32, layers=1)
    assert (dk.diffuse_blocks(m, 2, 4, 2) != dk.MASK).all()
