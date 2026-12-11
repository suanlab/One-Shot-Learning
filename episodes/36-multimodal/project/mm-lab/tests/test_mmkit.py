import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenes import make_scenes, Vocab, caption
import mmkit as mk


def test_scenes_and_vocab():
    D = make_scenes(200, seed=1)
    assert D["img"].shape == (200, 3, 32, 32) and 0 <= D["img"].min() and D["img"].max() <= 1
    V = Vocab(D["cap"] + D["q"] + D["a"])
    for c in D["cap"][:20]:
        assert V.decode(V.encode(c, 16)) == c
    for m in D["meta"]:
        if len(m) == 2:
            assert m[0][0] != m[1][0] and m[0][1] != m[1][1]      # 짝 질문의 답이 하나로 정해짐


def test_shapes_of_all_models():
    x = torch.rand(4, 3, 32, 32); t = torch.randint(3, 20, (4, 16))
    f, v = mk.ImageEncoder()(x)
    assert f.shape == (4, 64, 128) and v.shape == (4, 128)
    clip = mk.CLIP(31)
    loss, logits = clip(x, t)
    assert loss.ndim == 0 and logits.shape == (4, 4)
    for fu in ["text", "image", "concat", "cross"]:
        assert mk.VQA(31, 20, fu)(x, t[:, :8]).shape == (4, 20)
    cap = mk.Captioner(31)
    assert cap(x, t).shape == (4, 16, 31) and cap.generate(x, 10).shape[0] == 4
    assert mk.TextToImage()(torch.randn(4, 64)).shape == (4, 3, 32, 32)


def test_clip_learns_color_quickly():
    D = make_scenes(1200, seed=2)
    V = Vocab(D["cap"])
    T = np.array([V.encode(c, 16) for c in D["cap"]])
    mk.set_seed(0)
    m = mk.CLIP(len(V))
    h = mk.train_clip(m, D["img"][:1000], T[:1000], epochs=6)
    assert h["loss"][-1] < h["loss"][0]
    zi = mk.embed(m, X=D["img"][1000:]); zt = mk.embed(m, T=T[1000:])
    assert np.allclose(np.linalg.norm(zi, axis=1), 1, atol=1e-4)
    top = np.argmax(zt @ zi.T, 1)
    color = lambda i: D["meta"][1000 + i][0][0]
    hit = np.mean([color(i) == color(j) for i, j in enumerate(top)])
    assert hit > .35                                           # 찾은 그림의 (첫) 색이 맞음, 찍기 20%


def test_recall_at_k_identity():
    r = mk.recall_at_k(np.eye(10))
    assert all(np.isclose(v, 1.0) for v in r.values())


def test_vlm_shapes_and_exist_question():
    from scenes import exist_question
    D = make_scenes(100, seed=3)
    rng = np.random.default_rng(0)
    for m in D["meta"][:30]:
        q, a = exist_question(m, rng)
        c, s = q.split()[:2]
        assert a in ("예", "아니오") and q.endswith("있나 ?")
    x = torch.rand(4, 3, 32, 32); t = torch.randint(3, 20, (4, 10))
    for g, n in [(1, 1), (2, 4), (4, 16), (8, 64)]:
        m = mk.VLM(31, grid=g, L=24)
        assert m.n_img == n and m(x, t).shape == (4, 10, 31) and m.answer(x, t[:, :5], 2).shape == (4, 2)
    clip = mk.CLIP(31)
    m = mk.VLM(31, vision=clip.img)
    assert not any(p.requires_grad for p in m.enc.parameters())
