"""사진 읽기 · 저장 · 실습용 사진 만들기"""
import numpy as np


def load(path) -> np.ndarray:
    """PNG · JPG를 (H, W, 3) float32 배열(0 ~ 1)로 읽습니다."""
    import matplotlib.image as mpimg
    img = np.asarray(mpimg.imread(path))
    if img.dtype == np.uint8:                 # JPG는 0 ~ 255 정수
        img = img / 255.0
    if img.ndim == 2:                          # 흑백이면 세 채널로
        img = np.stack([img] * 3, axis=-1)
    return img[..., :3].astype(np.float32)     # 투명도(알파) 채널은 버림


def save(path, img: np.ndarray) -> None:
    """배열을 PNG로 저장합니다. 흑백(2차원)도 됩니다."""
    import matplotlib.pyplot as plt
    img = np.clip(img, 0, 1)
    if img.ndim == 2:
        plt.imsave(path, img, cmap="gray", vmin=0, vmax=1)
    else:
        plt.imsave(path, img)


def make_sample(h: int = 240, w: int = 360, seed: int = 2027) -> np.ndarray:
    """해 질 녘 산 풍경을 반복문 없이 배열 연산만으로 그립니다 (실습용 사진)."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h)[:, None]              # (H, 1) 세로 좌표
    x = np.linspace(0, 1, w)[None, :]              # (1, W) 가로 좌표
    top, bottom = np.array([0.16, 0.22, 0.55]), np.array([0.98, 0.62, 0.38])
    img = top + (bottom - top) * y[..., None] ** 1.4 * np.ones((1, w, 1))     # 하늘: 위에서 아래로 그라데이션
    sun = (x - 0.7) ** 2 + ((y - 0.52) * h / w) ** 2 < 0.012                    # 해: 원 안쪽은 True
    img[sun] = [1.0, 0.86, 0.45]
    far = 0.62 + 0.10 * np.sin(x * 9 + 1) + 0.05 * np.sin(x * 23)               # 먼 산 능선 (열마다 높이)
    near = 0.78 + 0.08 * np.sin(x * 5 + 3) + 0.03 * np.sin(x * 31)
    img[np.broadcast_to(y > far, (h, w))] = [0.36, 0.30, 0.52]
    img[np.broadcast_to(y > near, (h, w))] = [0.14, 0.17, 0.30]
    img += rng.normal(0, 0.008, img.shape)                                    # 사진 같은 잡음
    return np.clip(img, 0, 1).astype(np.float32)
