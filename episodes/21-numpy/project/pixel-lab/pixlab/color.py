"""색 줄이기: 포스터화와 k-평균. 모든 픽셀 × 모든 대표색 거리를 브로드캐스팅으로 한 번에."""
import numpy as np


def posterize(img, levels=4):
    return np.round(img * (levels - 1)) / (levels - 1)


def kmeans_colors(img, k=6, iters=10, seed=0, sample=20_000):
    """사진을 대표색 k개로. (픽셀, 1, 3) - (1, k, 3) → (픽셀, k, 3) 거리 계산 한 줄."""
    rng = np.random.default_rng(seed)
    px = img.reshape(-1, 3)
    pts = px[rng.choice(len(px), size=min(sample, len(px)), replace=False)]
    centers = pts[rng.choice(len(pts), size=k, replace=False)]
    for _ in range(iters):
        d = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)     # (n, k)
        label = d.argmin(axis=1)
        for j in range(k):                                                    # 대표색 k개만 도는 짧은 반복
            if np.any(label == j):
                centers[j] = pts[label == j].mean(axis=0)
    label = ((px[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    return centers[label].reshape(img.shape), centers


def channel_hist(img, bins=32):
    """채널별 밝기 히스토그램: (3, bins)."""
    return np.stack([np.histogram(img[..., c], bins=bins, range=(0, 1))[0] for c in range(3)])
