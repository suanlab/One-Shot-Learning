"""합성곱 필터: 흐리게 · 선명하게 · 윤곽선. 작은 창(커널)을 사진 위로 밀며 가중합."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = SOBEL_X.T


def convolve(img, kernel):
    """2차원 합성곱 (가장자리는 반사로 채움). 흑백(H, W) · 컬러(H, W, C) 모두.

    sliding_window_view로 (H, W, kh, kw) 모양의 「창 모음」 뷰를 만들고(복사 없음),
    커널과 곱해 마지막 두 축을 더합니다. 파이썬 반복문이 하나도 없습니다.
    """
    kh, kw = kernel.shape
    pad = [(kh // 2, kh // 2), (kw // 2, kw // 2)] + [(0, 0)] * (img.ndim - 2)
    p = np.pad(img, pad, mode="reflect")
    win = sliding_window_view(p, (kh, kw), axis=(0, 1))           # (H, W, [C,] kh, kw)
    return np.einsum("...ij,ij->...", win, kernel[::-1, ::-1]).astype(np.float32)


def convolve_loop(img, kernel):
    """같은 계산을 파이썬 반복문으로 (비교 · 검사용, 아주 느림)."""
    kh, kw = kernel.shape
    pad = [(kh // 2, kh // 2), (kw // 2, kw // 2)] + [(0, 0)] * (img.ndim - 2)
    p = np.pad(img, pad, mode="reflect")
    k = kernel[::-1, ::-1]
    out = np.zeros(img.shape, dtype=np.float32)
    for r in range(img.shape[0]):
        for c in range(img.shape[1]):
            acc = 0.0
            for i in range(kh):
                for j in range(kw):
                    acc = acc + p[r + i, c + j] * k[i, j]
            out[r, c] = acc
    return out


def box_kernel(size):
    return np.full((size, size), 1 / size ** 2, dtype=np.float32)


def gaussian_kernel(size=7, sigma=1.5):
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))     # 바깥 곱(브로드캐스팅)
    return (g / g.sum()).astype(np.float32)


def blur(img, size=7, sigma=None):
    k = gaussian_kernel(size, sigma or size / 4)
    return convolve(img, k)


def sharpen(img):
    return np.clip(convolve(img, SHARPEN), 0, 1)


def edges(img):
    """Sobel 윤곽선: 가로 · 세로 변화량의 크기 √(gx² + gy²)."""
    g = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32) if img.ndim == 3 else img
    gx, gy = convolve(g, SOBEL_X), convolve(g, SOBEL_Y)
    mag = np.hypot(gx, gy)
    return (mag / (mag.max() + 1e-8)).astype(np.float32)
