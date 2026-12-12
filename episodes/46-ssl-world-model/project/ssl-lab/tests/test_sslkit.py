import numpy as np
import torch

import sslkit as sk


def test_data():
    X, y = sk.make_shapes(30, seed=0)
    assert X.shape == (30, 1, 16, 16) and float(X.min()) >= 0 and float(X.max()) <= 1 and int(y.max()) < 6
    xa = sk.augment(X); xm, m = sk.mask_patches(X, .5)
    assert xa.shape == X.shape and m.shape == (30, 16) and int(m.sum(1)[0]) == 8


def test_losses():
    a, b = torch.randn(32, 8), torch.randn(32, 8)
    assert float(sk.methods.nt_xent(a, a)) < float(sk.methods.nt_xent(a, b))
    assert float(sk.methods.vicreg_loss(a, a)) < float(sk.methods.vicreg_loss(a, b))
    assert sk.eff_rank(torch.randn(200, 8)) > 6 and sk.eff_rank(torch.randn(200, 1) @ torch.randn(1, 8)) < 1.5


def test_methods_run():
    X, y = sk.make_shapes(64, seed=0)
    for f in [sk.train_ae, sk.train_simclr, sk.train_simsiam, sk.train_vicreg, sk.train_mae, sk.train_jepa]:
        enc, h = f(X, steps=2, bs=16)
        assert np.isfinite(h["loss"]).all() and sk.embed(enc, X).shape[0] == 64


def test_world():
    O, A, S = sk.collect(4, T=8)
    assert O.shape == (4, 9, 1, 16, 16) and A.shape == (4, 8, 2)
    assert float((sk.ball_pos(O[:, 3]) - S[:, 3, :2]).norm(dim=1).max()) < .05
    wm = sk.train_world(O, A, k=2, steps=2, bs=4)
    img, pos = sk.rollout_error(wm, O, A, S, H=5)
    assert len(pos) == 5
    env = sk.Ball(0); tr = sk.plan(wm, env, env.obs(np.r_[0, 0, 0, 0]), steps=2, n=8, elite=2)
    assert tr.shape == (3, 2)
