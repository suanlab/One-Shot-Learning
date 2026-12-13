import torch
import rsnkit as rk


def test_format():
    t = [4, ("*", 7), ("+", 3), ("*", 2)]
    assert rk.prompt(t) == "4*7+3*2=" and rk.cot(t) == "8|1|2>2." and rk.direct(t) == ">2."
    assert rk.answer("8|1|2>2.") == 2 and rk.steps("8|1|2>2.") == [8, 1, 2] and rk.answer("8|1") is None
    assert rk.step_ok(t, "8|1|2>2.") and not rk.step_ok(t, "8|0|2>2.") and rk.correct(t, "8|0|2>2.")


def test_batch_mask():
    ids, mask = rk.batch(["4*7=", "4*7+3*2="], [">8.", "8|1|2>2."])
    assert ids.shape[1] == 16 and mask[0].sum() == 3 and mask[1].sum() == 8 and mask[0, :4].sum() == 0


def test_solve_shapes():
    m = rk.GPT(rk.VOCAB, d=32, layers=1); P = rk.make(6, seed=1)
    sols = rk.solve(m, P, k=3, temp=1.0, max_new=12)
    assert len(sols) == 6 and all(len(s) == 3 for s in sols)
    b = rk.solve(m, P, budget=0, max_new=12)
    assert all(">" in s[0] or len(s[0]) == 12 for s in b)


def test_grpo_runs():
    m = rk.GPT(rk.VOCAB, d=32, layers=1); P = rk.make(200, seed=2)
    h = rk.grpo(m, P, lambda t, c: float(rk.correct(t, c)), steps=2, P=2, G=2, log=1)
    assert len(h["reward"]) == 2
