import torch
import mrgkit as mk


def test_world():
    w = mk.World(); X, Y = w.sample(0, 100)
    assert X.shape == (100, mk.D_IN) and Y.max() < mk.N_CLS
    assert not torch.equal(w.sample(0, 50)[1], w.sample(1, 50)[1])


def test_vectors_roundtrip():
    a, b = mk.Trunk(d=16), mk.Trunk(d=16); tau = mk.task_vector(a, b)
    c = mk.load(mk.clone(a), mk.arithmetic(a, [tau]))
    assert torch.allclose(mk.flat(c), mk.flat(b), atol=1e-6)
    assert torch.allclose(mk.average([a, b]), mk.interpolate(a, b, .5), atol=1e-6)


def test_ties_dare_shapes():
    a = mk.Trunk(d=16); taus = [torch.randn(mk.flat(a).numel()) for _ in range(3)]
    assert mk.ties(a, taus).shape == mk.flat(a).shape and mk.dare(a, taus).shape == mk.flat(a).shape
    assert 0 <= mk.sign_conflict(taus) <= 1


def test_sequential_runs():
    R = mk.sequential(mk.Trunk(d=16), mk.World(), [0, 1], steps=5, method="ewc", lam=1.0, n_train=200)
    assert len(R) == 2 and len(R[0]) == 2
