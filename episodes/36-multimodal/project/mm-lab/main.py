"""mm-lab: 색 도형 그림과 한국어 설명으로 멀티모달 실습 (가상 데이터, CPU).

    uv run main.py data               # 그림 · 설명 · 질문 예시 8개 → out/data.png
    uv run main.py train              # 그림 · 설명으로 CLIP 학습 → out/clip.pt (CPU 40초 안팎)
    uv run main.py search 빨간 원      # 글로 그림 찾기: 가장 가까운 그림 8개 → out/search.png
    uv run main.py classify           # 제로샷 분류: 「빨간」·「원」 같은 낱말만으로 색 · 모양 맞히기
    uv run main.py evaluate           # 글 → 그림 검색: 위 k개 안에 설명이 똑같은 그림이 있는 비율
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenes import make_scenes, Vocab, CNAMES, SHAPES
import mmkit as mk

OUT = Path(__file__).parent / "out"
L = 16


def _data(n=8000):
    D = make_scenes(n)
    V = Vocab(D["cap"] + D["q"] + D["a"])
    T = np.array([V.encode(c, L) for c in D["cap"]])
    return D, V, T


def _show(ax, img, title):
    ax.imshow(img.transpose(1, 2, 0)); ax.set_title(title, fontsize=9); ax.axis("off")


def data(n=8):
    OUT.mkdir(exist_ok=True)
    D = make_scenes(int(n), seed=0)
    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    for i, ax in enumerate(axes.flat):
        _show(ax, D["img"][i], f"{D['cap'][i]}\n{D['q'][i]} → {D['a'][i]}")
        print(f"{i}: {D['cap'][i]}  |  {D['q'][i]} → {D['a'][i]}")
    plt.tight_layout(); plt.savefig(OUT / "data.png", dpi=100); plt.close()
    print(f"→ {OUT / 'data.png'}")


def train(epochs=8):
    OUT.mkdir(exist_ok=True)
    D, V, T = _data()
    mk.set_seed(36)
    model = mk.CLIP(len(V))
    h = mk.train_clip(model, D["img"][:7000], T[:7000], epochs=int(epochs))
    torch.save(model.state_dict(), OUT / "clip.pt")
    print(f"CLIP {int(epochs)} epoch · {h['seconds']:.0f}초 · 마지막 손실 {h['loss'][-1]:.3f} · 온도 {h['temp'][-1]:.3f} → {OUT / 'clip.pt'}")
    return model


def _load():
    D, V, T = _data()
    model = mk.CLIP(len(V))
    model.load_state_dict(torch.load(OUT / "clip.pt", weights_only=True))
    return model.eval(), D, V, T


def search(*words, k=8):
    text = " ".join(words) or "빨간 원"
    model, D, V, T = _load()
    te = np.arange(7000, 8000)
    zi = mk.embed(model, X=D["img"][te]); zt = mk.embed(model, T=np.array([V.encode(text, L)]))
    s = (zt @ zi.T)[0]; top = np.argsort(-s)[:k]
    fig, axes = plt.subplots(1, k, figsize=(1.6 * k, 2.4))
    for ax, j in zip(axes, top):
        _show(ax, D["img"][te[j]], f"{s[j]:.2f}")
    fig.suptitle(f"「{text}」로 찾은 그림 {k}개 (숫자 = 코사인 유사도)")
    plt.tight_layout(); plt.savefig(OUT / "search.png", dpi=100); plt.close()
    for j in top:
        print(f"{s[j]:.3f}  {D['cap'][te[j]]}")
    print(f"→ {OUT / 'search.png'}")
    return top


def classify():
    model, D, V, T = _load()
    one = np.array([i for i in range(7000, 8000) if len(D["meta"][i]) == 1])
    zi = mk.embed(model, X=D["img"][one])
    res = {}
    for name, labels, f in [("색", CNAMES, 0), ("모양", SHAPES, 1)]:
        zp = mk.embed(model, T=np.array([V.encode(w, L) for w in labels]))
        pred = (zi @ zp.T).argmax(1)
        y = np.array([D["meta"][i][0][f] for i in one])
        res[name] = (pred == y).mean()
        print(f"제로샷 {name}: {res[name]:.1%} (찍기 {1 / len(labels):.0%}) · 후보 = {', '.join(labels)}")
    return res


def evaluate():
    model, D, V, T = _load()
    te = np.arange(7000, 8000)
    zi = mk.embed(model, X=D["img"][te]); zt = mk.embed(model, T=T[te])
    cap = np.array(D["cap"])[te]; same = cap[:, None] == cap[None]
    top = np.argsort(-(zt @ zi.T), 1)
    res = {}
    for k in (1, 5, 10):
        res[k] = same[np.arange(len(te))[:, None], top[:, :k]].any(1).mean()
        print(f"글 → 그림 검색: 위 {k:2d}개 안에 설명이 똑같은 그림이 있음 {res[k]:.1%}")
    return res


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["data"]
    {"data": data, "train": train, "search": search, "classify": classify, "evaluate": evaluate}[cmd](*args)
