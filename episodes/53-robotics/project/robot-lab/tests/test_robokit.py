import torch
import robokit as rk


def test_expert_succeeds():
    for env in (rk.Env(), rk.Env(current=0.04), rk.Env(obstacle=True)):
        o = env.reset(50, seed=1); side = torch.ones(50)
        for t in range(rk.T_MAX): o = env.step(rk.expert.act(env, o, side))
        assert env.success().float().mean() > .9


def test_demo_shapes():
    O, A, s = rk.expert.demos(rk.Env(obstacle=True), 10, H=4)
    assert O.shape[1] == 4 and A.shape[1:] == (4, 2) and set(s.tolist()) <= {-1.0, 1.0}


def test_policies_run():
    env = rk.Env(); bc = rk.BC(H=4); dp = rk.Diffusion(H=4, K=10)
    assert rk.rollout(env, bc.act, 5).shape == (5,)
    assert dp.sample(torch.zeros(3, 4), steps=3).shape == (3, 4, 2)


def test_vla_and_world_model():
    I, Tk, A = rk.vla.demos(4); m = rk.vla.VLA()
    assert m(I[:2], Tk[:2]).shape == (2, 2) and rk.vla.text(torch.tensor(1)) == "파란 목표로 가"
    S, Ac, S2 = rk.worldmodel.explore(rk.Env(current=0.04), n=5, steps=3)
    assert rk.worldmodel.Dynamics()(S, Ac).shape == S2.shape
