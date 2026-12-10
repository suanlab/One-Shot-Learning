"""도형(원 · 네모 · 세모 · 별 …)을 무작위 위치 · 크기 · 각도 · 색으로 그린 가상 이미지.
배경 잡음 · 그러데이션을 섞어 너무 쉽지 않게 하고, 정답(종류 · 상자 · 마스크 · 캡션)을 함께 돌려줍니다."""
import cv2
import numpy as np

SHAPES = ["원", "네모", "세모", "별"]
NEW_SHAPES = ["십자", "육각형", "고리", "반달"]          # 전이 학습에서 처음 보는 도형
COLORS = {"빨강": (230, 60, 60), "파랑": (60, 110, 235), "초록": (40, 170, 80), "노랑": (240, 200, 40), "보라": (150, 70, 200)}


def _poly(kind, cx, cy, r, ang):
    if kind == "네모":
        k, rr = 4, [r] * 4
    elif kind == "세모":
        k, rr = 3, [r * 1.15] * 3
    elif kind == "별":
        k, rr = 10, [r * 1.1, r * .45] * 5
    elif kind == "육각형":
        k, rr = 6, [r] * 6
    elif kind == "십자":
        pts = np.array([[-1, -.33], [-.33, -.33], [-.33, -1], [.33, -1], [.33, -.33], [1, -.33], [1, .33], [.33, .33], [.33, 1],
                        [-.33, 1], [-.33, .33], [-1, .33]]) * r
        c, s = np.cos(ang), np.sin(ang)
        pts = pts @ np.array([[c, -s], [s, c]]).T + [cx, cy]
        return pts
    else:
        raise ValueError(kind)
    t = ang + np.arange(k) * 2 * np.pi / k
    return np.stack([cx + np.array(rr) * np.cos(t), cy + np.array(rr) * np.sin(t)], 1)


def _draw(img, mask, kind, cx, cy, r, ang, color, sid):
    S = 4                                                        # 4배로 그려서 줄이면 테두리가 부드러움
    big = np.zeros((img.shape[0] * S, img.shape[1] * S), np.uint8)
    if kind == "원":
        cv2.circle(big, (int(cx * S), int(cy * S)), int(r * S), 255, -1, cv2.LINE_AA)
    elif kind == "고리":
        cv2.circle(big, (int(cx * S), int(cy * S)), int(r * S), 255, -1, cv2.LINE_AA)
        cv2.circle(big, (int(cx * S), int(cy * S)), int(r * .55 * S), 0, -1, cv2.LINE_AA)
    elif kind == "반달":
        cv2.circle(big, (int(cx * S), int(cy * S)), int(r * S), 255, -1, cv2.LINE_AA)
        dx, dy = np.cos(ang) * r * .55, np.sin(ang) * r * .55
        cv2.circle(big, (int((cx + dx) * S), int((cy + dy) * S)), int(r * .9 * S), 0, -1, cv2.LINE_AA)
    else:
        cv2.fillPoly(big, [(_poly(kind, cx, cy, r, ang) * S).astype(np.int32)], 255, cv2.LINE_AA)
    a = cv2.resize(big, img.shape[1::-1], interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    img[:] = img * (1 - a) + np.array(color, np.float32) * a
    if mask is not None:
        mask[a[..., 0] > .5] = sid
    ys, xs = np.where(a[..., 0] > .5)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None


def _background(rng, size):
    base = rng.uniform(200, 250, 3)
    g = np.linspace(0, 1, size)[None, :, None] * rng.uniform(-40, 40, 3)
    if rng.random() < .5:
        g = g.transpose(1, 0, 2)
    img = np.clip(base + g + rng.normal(0, 10, (size, size, 3)), 0, 255).astype(np.float32)
    return np.broadcast_to(img, (size, size, 3)).copy()


def make_classification(n=4000, size=32, seed=29, kinds=SHAPES, noise=12):
    """도형 하나짜리 이미지 n장: X (n, size, size, 3) uint8, y (n,), 색 이름 목록"""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, size, size, 3), np.uint8); y = np.zeros(n, np.int64); cols = []
    for i in range(n):
        img = _background(rng, size)
        k = rng.integers(len(kinds)); cname = list(COLORS)[rng.integers(len(COLORS))]
        r = rng.uniform(.18, .32) * size
        cx, cy = rng.uniform(r + 1, size - r - 1, 2)
        _draw(img, None, kinds[k], cx, cy, r, rng.uniform(0, 2 * np.pi), COLORS[cname], 1)
        img += rng.normal(0, noise, img.shape)
        X[i] = np.clip(img, 0, 255).astype(np.uint8); y[i] = k; cols.append(cname)
    return X, y, cols


def make_scenes(n=2000, size=64, seed=29, max_objects=3, kinds=SHAPES):
    """도형 1 ~ max_objects개가 있는 장면: 이미지 · 물체 목록 [(종류, x1, y1, x2, y2)] · 분할 마스크(0 = 배경, k+1 = 종류)"""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, size, size, 3), np.uint8); M = np.zeros((n, size, size), np.uint8); objs = []
    for i in range(n):
        img = _background(rng, size); mask = np.zeros((size, size), np.uint8); boxes = []; centers = []
        for _ in range(rng.integers(1, max_objects + 1)):
            for _try in range(20):
                r = rng.uniform(.09, .17) * size
                cx, cy = rng.uniform(r + 1, size - r - 1, 2)
                if all(np.hypot(cx - a, cy - b) > r + rb + 2 for a, b, rb in centers):
                    break
            else:
                continue
            k = rng.integers(len(kinds)); cname = list(COLORS)[rng.integers(len(COLORS))]
            box = _draw(img, mask, kinds[k], cx, cy, r, rng.uniform(0, 2 * np.pi), COLORS[cname], k + 1)
            centers.append((cx, cy, r)); boxes.append((int(k), *box))
        img += rng.normal(0, 8, img.shape)
        X[i] = np.clip(img, 0, 255).astype(np.uint8); M[i] = mask; objs.append(boxes)
    return X, objs, M


def caption(kind, color):
    """CLIP 실습용 캡션: 「빨간 원」처럼"""
    adj = {"빨강": "빨간", "파랑": "파란", "초록": "초록", "노랑": "노란", "보라": "보라"}[color]
    return f"{adj} {kind}"
