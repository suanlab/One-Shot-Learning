"""밝기 · 대비 · 흑백 · 세피아 · 히스토그램 평활화: 픽셀마다 같은 계산 (벡터화)"""
import numpy as np

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)    # 사람 눈은 초록에 가장 민감
SEPIA = np.array([[0.393, 0.769, 0.189],
                  [0.349, 0.686, 0.168],
                  [0.272, 0.534, 0.131]], dtype=np.float32)


def grayscale(img):
    """(H, W, 3) → (H, W): 채널 축의 가중 평균. 행렬 곱 한 번."""
    return img @ GRAY_WEIGHTS


def brightness(img, amount):
    """모든 픽셀에 같은 값을 더합니다 (브로드캐스팅)."""
    return np.clip(img + amount, 0, 1)


def contrast(img, factor):
    """평균에서 멀어지게(factor > 1) 또는 가까워지게."""
    m = img.mean()
    return np.clip((img - m) * factor + m, 0, 1)


def gamma(img, g):
    return np.clip(img, 0, 1) ** g


def invert(img):
    return 1.0 - img


def threshold(img, t=0.5):
    """흑백 사진을 t보다 밝으면 1, 아니면 0으로 (불리언 마스크)."""
    g = grayscale(img) if img.ndim == 3 else img
    return (g > t).astype(np.float32)


def sepia(img):
    """픽셀마다 색 벡터에 3 × 3 행렬을 곱합니다: (H, W, 3) @ (3, 3)ᵀ."""
    return np.clip(img @ SEPIA.T, 0, 1)


def equalize(img, bins=256):
    """히스토그램 평활화: 밝기 누적 분포로 값을 다시 매겨 어두운 사진을 고르게 폅니다."""
    g = grayscale(img) if img.ndim == 3 else img
    hist, edges = np.histogram(g, bins=bins, range=(0, 1))
    cdf = hist.cumsum() / hist.sum()
    return np.interp(g, edges[:-1], cdf).astype(np.float32)
