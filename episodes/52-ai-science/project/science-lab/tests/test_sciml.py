import math
import torch
import sciml as sm


def test_energy_invariance():
    X, E = sm.particles.make(20, seed=1)
    assert torch.allclose(sm.particles.energy(sm.particles.rotate(X, 0.7)), E, atol=1e-4)
    assert torch.allclose(sm.particles.energy(X[:, torch.randperm(5)]), E, atol=1e-4)
    m = sm.geo.PairNet()
    assert torch.allclose(m(sm.particles.rotate(X, 1.3) + 2.0), m(X), atol=1e-4)


def test_burgers_and_fno_resolution():
    u0, uT = sm.burgers.make(4, 32, seed=0)
    assert u0.shape == (4, 32) and not (uT != uT).any()
    f = sm.neuralop.FNO(c=8, modes=4, layers=1)
    assert f(torch.randn(2, 32)).shape == (2, 32) and f(torch.randn(2, 64)).shape == (2, 64)


def test_projectile():
    r = sm.projectile.simulate(torch.tensor([20.0]), torch.tensor([45.0]), torch.tensor([0.0]))
    assert abs(r.item() - 20 ** 2 / 9.81) < 0.2


def test_pinn_residual_exact_small():
    t = torch.linspace(0, 1, 5)
    assert sm.pinn.exact(t).shape == (5,) and sm.pinn.exact(torch.zeros(1)).item() == 1.0
