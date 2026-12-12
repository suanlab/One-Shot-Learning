import numpy as np
import torch

import tttkit as tk


def test_data_and_shifts():
    X, y = tk.make_shapes(20, 0)
    for k in tk.SHIFTS:
        xs = tk.shift(X, k)
        assert xs.shape == X.shape and float(xs.min()) >= -1e-6 and float(xs.max()) <= 1 + 1e-6
    xr, r = tk.rotate4(X); assert xr.shape == X.shape and int(r.max()) < 4


def test_adapt_methods_run():
    X, Y = tk.make_shapes(64, 0); m, _ = tk.train_source(X, Y, steps=2, bs=16)
    for p in [tk.bn_adapt(m, X, 32), tk.tent(m, X, 32), tk.ttt(m, X, 32, steps=1), tk.tta(m, X, n=2)]:
        assert p.shape == (64,)
    assert len(tk.continual(m, [X, X], [Y, Y], bs=32)) == 2


def test_reason_tools():
    P = tk.make_problems(5, seed=0); p, a = P[0]
    assert tk.check(p, a) and not tk.check(p, "00000")
    assert tk.decode(tk.encode(p + a)) == p + a and tk.vote(["1", "2", "2"]) == "2"


def test_sampling_shapes():
    m, _ = tk.train_solver(steps=2, bs=8); pr = [p for p, _ in tk.make_problems(3)]
    A, LP = tk.sample(m, pr, 4); assert len(A) == 3 and len(A[0]) == 4 and LP.shape == (3, 4)
    assert len(tk.greedy(m, pr)[0]) == tk.ALEN
