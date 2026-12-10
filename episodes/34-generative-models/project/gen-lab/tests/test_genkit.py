import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import genkit as gk
from shapes import make_shapes, make_2d


def test_data():
    x, y = make_shapes(40, seed=1)
    assert x.shape == (40, 1, 16, 16) and 0 <= x.min() and x.max() <= 1 and set(y) == {0, 1, 2, 3}
    p, _ = make_2d("moons", 100)
    assert p.shape == (100, 2)


def test_pixelcnn_mask_is_causal():
    m = gk.PixelCNN(ch=8, layers=2)
    x = torch.zeros(1, 1, 16, 16, requires_grad=True)
    m(x)[0, 0, 5, 5].backward()
    g = x.grad[0, 0].abs() > 0
    assert not g[5, 5:].any() and not g[6:].any()       # 자기 자신 · 오른쪽 · 아래는 보지 않음


def test_flow_inverse_and_vae_shapes():
    gk.set_seed(0)
    f = gk.RealNVP(4)
    x = torch.randn(10, 2)
    z, _ = f(x)
    y = z
    for l in reversed(f.layers): y = l.inverse(y)
    assert torch.allclose(y, x, atol=1e-5)
    vae = gk.VAE(4)
    logits, mu, lv = vae(torch.rand(3, 1, 16, 16))
    assert logits.shape == (3, 1, 16, 16) and mu.shape == (3, 4)


def test_ddpm_learns_2d():
    gk.set_seed(0)
    p, _ = make_2d("rings", 2000)
    sch = gk.Schedule()
    m = gk.Denoiser2D(64)
    h = gk.train_ddpm(m, p, sch, steps=600, bs=256)
    assert h["loss"][-1] < h["loss"][0]
    s = gk.ddpm_sample(m, sch, (500, 2), seed=0, clip=None).numpy()
    r = np.linalg.norm(s, axis=1)
    assert np.mean((np.abs(r - .8) < .35) | (np.abs(r - 1.8) < .35)) > .6
