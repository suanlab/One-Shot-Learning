"""vision-lab: 가상 도형 이미지로 분류 · 검출

  uv run main.py train              작은 CNN 도형 분류기 학습 → out/cnn.pt
  uv run main.py sample             예시 이미지 PNG 8장 → out/samples/
  uv run main.py predict out/samples/0.png
  uv run main.py detect             격자 검출기(YOLO식) 학습 → 평가 mAP · out/detector.pt
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import visionkit as V
from shapes import SHAPES, make_classification, make_scenes

OUT = Path(__file__).parent / "out"
torch.set_num_threads(2)


def train():
    S = V.shape_splits(4000)
    L = V.loaders(S)
    V.set_seed(29)
    m = V.SmallCNN(ch=(8, 16, 32))
    hist = V.fit(m, L[0], L[1], epochs=8, lr=3e-3, patience=4)
    res = V.evaluate(m, L[2])
    OUT.mkdir(exist_ok=True)
    torch.save(m.state_dict(), OUT / "cnn.pt")
    print(f"학습 {len(hist['val'])}번 · 파라미터 {V.count_params(m):,}개 · 평가 정확도 {res['acc']:.1%} → {OUT / 'cnn.pt'}")


def sample(n=8):
    X, y, _ = make_classification(n, seed=123)
    d = OUT / "samples"; d.mkdir(parents=True, exist_ok=True)
    for i, (x, k) in enumerate(zip(X, y)):
        cv2.imwrite(str(d / f"{i}.png"), cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
    print(f"{n}장 → {d} (정답: {', '.join(SHAPES[k] for k in y)})")


def predict(paths):
    m = V.SmallCNN(ch=(8, 16, 32)); m.load_state_dict(torch.load(OUT / "cnn.pt")); m.eval()
    imgs = [cv2.resize(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), (32, 32), interpolation=cv2.INTER_AREA) for p in paths]
    with torch.no_grad():
        pr = m(V.to_tensor(np.stack(imgs))).softmax(1)
    return [(SHAPES[int(p.argmax())], float(p.max())) for p in pr]


def detect():
    X, objs, _ = make_scenes(2400)
    Xt, T = V.to_tensor(X), V.grid_targets(objs)
    tr = DataLoader(TensorDataset(Xt[:2000], T[:2000]), batch_size=32, shuffle=True)
    V.set_seed(29)
    det = V.GridDetector()
    opt = torch.optim.AdamW(det.parameters(), lr=2e-3, weight_decay=1e-4)
    for ep in range(8):
        det.train()
        for x, y in tr:
            loss = V.grid_loss(det(x), y); opt.zero_grad(); loss.backward(); opt.step()
    det.eval()
    with torch.no_grad():
        P = det(Xt[2000:])
    aps = V.average_precision([V.decode(p, conf=.3) for p in P], objs[2000:])
    OUT.mkdir(exist_ok=True)
    torch.save(det.state_dict(), OUT / "detector.pt")
    print(" · ".join(f"{s} AP {a:.2f}" for s, a in zip(SHAPES, aps)), f"→ mAP@0.5 {np.mean(aps):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "sample", "predict", "detect"])
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    if a.cmd == "train":
        train()
    elif a.cmd == "sample":
        sample()
    elif a.cmd == "predict":
        for p, (k, s) in zip(a.paths, predict(a.paths)):
            print(f"{p}: {k} {s:.0%}")
    else:
        detect()
    sys.exit(0)
