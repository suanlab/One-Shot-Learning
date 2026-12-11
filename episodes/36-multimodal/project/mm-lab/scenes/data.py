"""실습용 가상 멀티모달 데이터 (실제 데이터 아님): 32 × 32 색 도형 그림 + 한국어 설명 + 질문 · 답.

- 그림 하나에 도형 1개(위치 4곳) 또는 2개(왼쪽 · 오른쪽).
- 도형마다 색 5 · 모양 4 · 크기 2.
- 설명: 「왼쪽 위에 큰 빨간 원」 · 「왼쪽에 작은 파란 네모 , 오른쪽에 큰 노란 십자」
- 질문: 몇 개 · 무슨 색 · 무슨 모양 · 어디 · (도형 2개일 때) 「원 은 무슨 색」처럼 짝을 맞춰야 하는 질문
"""
import numpy as np

COLORS = {"빨간": (230, 57, 70), "파란": (66, 126, 240), "초록": (34, 197, 94), "노란": (252, 192, 0), "보라": (168, 66, 234)}
CNAMES = list(COLORS)
SHAPES = ["원", "네모", "세모", "십자"]
SIZES = ["작은", "큰"]
POS1 = ["왼쪽 위", "오른쪽 위", "왼쪽 아래", "오른쪽 아래"]
CENTERS1 = [(.28, .28), (.72, .28), (.28, .72), (.72, .72)]
POS2 = ["왼쪽", "오른쪽"]
CENTERS2 = [(.27, .5), (.73, .5)]


def _mask(shape, cx, cy, r, S):
    yy, xx = (np.mgrid[0:S, 0:S] + .5) / S
    x, y = xx - cx, yy - cy
    if shape == 0: return x ** 2 + y ** 2 < r ** 2
    if shape == 1: return (np.abs(x) < r * .85) & (np.abs(y) < r * .85)
    if shape == 2: return (y < r * .75) & (y > -r + 2 * np.abs(x) * 1.0)
    t = r * .32
    return ((np.abs(x) < t) & (np.abs(y) < r)) | ((np.abs(y) < t) & (np.abs(x) < r))


def render(objs, size=32, noise=0.03, rng=None):
    """objs: [(색 번호, 모양 번호, 크기 번호, 중심 x, 중심 y)] → (3, size, size) 0 ~ 1."""
    S = size * 2
    img = np.ones((S, S, 3)) * 0.96
    for c, s, z, cx, cy in objs:
        r = (.11, .17)[z]
        img[_mask(s, cx, cy, r, S)] = np.array(COLORS[CNAMES[c]]) / 255
    img = img.reshape(size, 2, size, 2, 3).mean((1, 3))
    if rng is not None and noise:
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 1)
    return img.transpose(2, 0, 1).astype(np.float32)


def caption(objs_meta):
    if len(objs_meta) == 1:
        c, s, z, p = objs_meta[0]
        return f"{POS1[p]} 에 {SIZES[z]} {CNAMES[c]} {SHAPES[s]}"
    parts = [f"{POS2[p]} 에 {SIZES[z]} {CNAMES[c]} {SHAPES[s]}" for c, s, z, p in objs_meta]
    return " , ".join(parts)


def questions(objs_meta, rng):
    """그림 하나에 질문 · 답 하나."""
    if len(objs_meta) == 1:
        c, s, z, p = objs_meta[0]
        k = rng.integers(4)
        return [("몇 개 ?", "1개"), ("무슨 색 ?", CNAMES[c]), ("무슨 모양 ?", SHAPES[s]), ("어디 ?", POS1[p])][k]
    (c1, s1, _, _), (c2, s2, _, _) = objs_meta
    k = rng.integers(3)
    if k == 0: return ("몇 개 ?", "2개")
    i = rng.integers(2)
    c, s = (c1, s1) if i == 0 else (c2, s2)
    if k == 1: return (f"{SHAPES[s]} 은 무슨 색 ?", CNAMES[c])
    return (f"{CNAMES[c]} 것은 무슨 모양 ?", SHAPES[s])


def make_scenes(n=8000, size=32, p_two=.5, seed=36):
    """→ dict(img (n, 3, size, size), cap [str], q [str], a [str], meta [[(색, 모양, 크기, 위치)]])."""
    rng = np.random.default_rng(seed)
    imgs, caps, qs, ans, metas = [], [], [], [], []
    for _ in range(n):
        if rng.random() < p_two:
            while True:
                m = [(int(rng.integers(5)), int(rng.integers(4)), int(rng.integers(2)), p) for p in (0, 1)]
                if m[0][0] != m[1][0] and m[0][1] != m[1][1]: break     # 색 · 모양이 겹치지 않게 (질문이 하나로 정해지도록)
            objs = [(c, s, z, *CENTERS2[p]) for c, s, z, p in m]
        else:
            m = [(int(rng.integers(5)), int(rng.integers(4)), int(rng.integers(2)), int(rng.integers(4)))]
            objs = [(c, s, z, *CENTERS1[p]) for c, s, z, p in m]
        objs = [(c, s, z, cx + rng.normal(0, .025), cy + rng.normal(0, .025)) for c, s, z, cx, cy in objs]
        imgs.append(render(objs, size, rng=rng)); caps.append(caption(m)); metas.append(m)
        q, a = questions(m, rng); qs.append(q); ans.append(a)
    return dict(img=np.stack(imgs), cap=caps, q=qs, a=ans, meta=metas)


class Vocab:
    def __init__(self, texts, specials=("<pad>", "<s>", "</s>")):
        words = sorted({w for t in texts for w in t.split()})
        self.itos = list(specials) + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text, length=None, bos=False, eos=False):
        ids = ([1] if bos else []) + [self.stoi[w] for w in text.split()] + ([2] if eos else [])
        if length: ids = (ids + [0] * length)[:length]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            if i == 2: break
            if i > 2: out.append(self.itos[i])
        return " ".join(out)

    def __len__(self):
        return len(self.itos)


def exist_question(objs_meta, rng, p_yes=.5):
    """「빨간 원 이 있나 ?」 → 「예」 · 「아니오」 (환각 실험용). p_yes: 정답이 「예」인 질문의 비율."""
    have = {(c, s) for c, s, _, _ in objs_meta}
    if rng.random() < p_yes:
        c, s = sorted(have)[rng.integers(len(have))]; a = "예"
    else:
        while True:
            c, s = int(rng.integers(5)), int(rng.integers(4))
            if (c, s) not in have: break
        a = "아니오"
    return f"{CNAMES[c]} {SHAPES[s]} 이 있나 ?", a
