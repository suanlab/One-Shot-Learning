"""실습이 깨지지 않았는지 확인하는 테스트."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import visionkit as V  # noqa: E402
from shapes import make_classification, make_scenes  # noqa: E402


def test_data_shapes():
    X, y, cols = make_classification(10)
    assert X.shape == (10, 32, 32, 3) and X.dtype.name == "uint8" and len(cols) == 10
    S, objs, M = make_scenes(5)
    assert S.shape == (5, 64, 64, 3) and M.shape == (5, 64, 64) and all(1 <= len(o) <= 3 for o in objs)


def test_model_outputs():
    x = torch.randn(2, 3, 32, 32)
    for m in [V.MLP(), V.SmallCNN(), V.TinyResNet(), V.ViT()]:
        assert m(x).shape == (2, 4)
    assert V.UNet()(torch.randn(2, 3, 64, 64)).shape == (2, 5, 64, 64)
    assert V.GridDetector()(torch.randn(2, 3, 64, 64)).shape == (2, 8, 8, 9)


def test_iou_nms():
    assert V.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert abs(V.iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9
    assert V.nms([(0, 0, 10, 10), (1, 1, 10, 10), (20, 20, 30, 30)], [.9, .8, .7]) == [0, 2]


def test_cnn_learns():
    S = V.shape_splits(1600)
    L = V.loaders(S)
    V.set_seed(29)
    m = V.SmallCNN(ch=(8, 16, 32))
    V.fit(m, L[0], L[1], epochs=8, lr=3e-3)
    assert V.evaluate(m, L[2])["acc"] > .85
