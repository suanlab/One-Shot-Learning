"""gen-lab: 가상 도형 그림으로 생성 모델 실습.

    uv run main.py data               # 가상 도형 6,000장 → out/real.png (미리 보기)
    uv run main.py train              # VAE + 조건부 확산 모델 학습 → out/models.pt (CPU 5분 안팎)
    uv run main.py generate 세모 16   # 「세모」 16장 생성 → out/세모.png
    uv run main.py evaluate           # 진짜 · VAE · 확산(가이던스 0 · 1 · 3): Fréchet 거리 · 부류 정확도
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import genkit as gk
from shapes import make_shapes, CLASSES

OUT = Path(__file__).parent / "out"


def _data():
    x, y = make_shapes()
    return x[:5000], y[:5000], x[5000:], y[5000:]


def _grid(imgs, path, cols=8):
    rows = -(-len(imgs) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * .9, rows * .9))
    for a, im in zip(np.ravel(axes), list(imgs) + [None] * (rows * cols - len(imgs))):
        a.axis("off")
        if im is not None: a.imshow(im[0], cmap="gray_r", vmin=0, vmax=1)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()


def data():
    OUT.mkdir(exist_ok=True)
    x, y, *_ = _data()
    _grid(x[:32], OUT / "real.png")
    print(f"도형 {len(x):,}장 (학습) · 16 × 16 · 부류 {len(CLASSES)}개 ({' · '.join(CLASSES)}) → {OUT / 'real.png'}")


def save(vae, unet, clf):
    OUT.mkdir(exist_ok=True)
    torch.save({"vae": vae.state_dict(), "unet": unet.state_dict(), "clf": clf.state_dict()}, OUT / "models.pt")
    print(f"VAE 파라미터 {gk.count_params(vae):,}개 · 확산 U-Net {gk.count_params(unet):,}개 → {OUT / 'models.pt'}")


def train(steps=4000):
    x, y, *_ = _data()
    gk.set_seed(34); vae = gk.VAE(8); gk.train_autoencoder(vae, x, epochs=20)
    gk.set_seed(34); unet = gk.TinyUNet(); h = gk.train_ddpm(unet, x * 2 - 1, gk.Schedule(), steps=int(steps), bs=64, y=y, p_uncond=.2)
    gk.set_seed(34); clf = gk.train_classifier(gk.ShapeNet(), x, y)
    print(f"확산 모델 {h['seconds']:.0f}초 · 마지막 손실 {h['loss'][-1]:.3f}")
    save(vae, unet, clf)


def _load():
    ck = torch.load(OUT / "models.pt", weights_only=False)
    vae, unet, clf = gk.VAE(8), gk.TinyUNet(), gk.ShapeNet()
    vae.load_state_dict(ck["vae"]); unet.load_state_dict(ck["unet"]); clf.load_state_dict(ck["clf"])
    return vae.eval(), unet.eval(), clf.eval()


def generate(shape="세모", n=16, guidance=1.0, seed=0):
    k, n = CLASSES.index(shape), int(n)
    _, unet, clf = _load()
    s = gk.ddpm_sample(unet, gk.Schedule(), (n, 1, 16, 16), y=torch.full((n,), k), guidance=float(guidance), seed=int(seed))
    imgs = ((s + 1) / 2).clamp(0, 1).numpy()
    _, pred = gk.class_hist(clf, imgs)
    _grid(imgs, OUT / f"{shape}.png")
    print(f"「{shape}」 {n}장 생성 (가이던스 {float(guidance):g}) · 분류기가 「{shape}」로 본 비율 {np.mean(pred == k):.0%} → {OUT / f'{shape}.png'}")
    return imgs


def evaluate(n=400):
    _, _, xt, yt = _data()
    vae, unet, clf = _load()
    fr = gk.features(clf, xt)
    rows = {"진짜 (평가 그림)": (xt[:n], yt[:n]), "VAE": (vae.sample(n).numpy(), None)}
    y = torch.arange(n) % 4
    for w in (0, 1, 3):
        s = gk.ddpm_sample(unet, gk.Schedule(), (n, 1, 16, 16), y=y, guidance=w, seed=0)
        rows[f"확산 · 가이던스 {w}"] = (((s + 1) / 2).clamp(0, 1).numpy(), y.numpy())
    print(f"{'':16s} Fréchet 거리(낮을수록)  부류 정확도")
    res = {}
    for name, (imgs, want) in rows.items():
        fd = gk.frechet_distance(fr, gk.features(clf, imgs))
        _, pred = gk.class_hist(clf, imgs)
        acc = np.mean(pred == want) if want is not None else float("nan")
        res[name] = (fd, acc)
        print(f"{name:16s} {fd:10.1f}  {'-' if want is None else f'{acc:10.1%}'}")
    return res


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["evaluate"]
    {"data": data, "train": train, "generate": generate, "evaluate": evaluate}[cmd](*args)
