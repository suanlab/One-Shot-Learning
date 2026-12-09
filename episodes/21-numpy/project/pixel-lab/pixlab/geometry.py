"""뒤집기 · 회전 · 자르기 · 크기 바꾸기: 픽셀 값은 그대로, 위치만 바꾸는 인덱싱"""
import numpy as np


def flip_h(img):
    return img[:, ::-1]          # 열 순서를 거꾸로 (뷰: 복사 없음)


def flip_v(img):
    return img[::-1]


def rotate90(img, k=1):
    """반시계로 90° × k. 축을 바꾸고(전치) 뒤집기."""
    return np.rot90(img, k, axes=(0, 1))


def crop(img, top, left, height, width):
    return img[top:top + height, left:left + width]


def resize_nearest(img, h, w):
    """가장 가까운 픽셀 고르기: 행 번호 배열과 열 번호 배열로 팬시 인덱싱."""
    rows = (np.arange(h) * img.shape[0] / h).astype(int)
    cols = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[rows[:, None], cols[None, :]]


def mosaic(img, block=12):
    """모자이크: 블록 단위로 reshape해 평균을 낸 뒤 다시 늘립니다."""
    h, w = (img.shape[0] // block) * block, (img.shape[1] // block) * block
    small = img[:h, :w].reshape(h // block, block, w // block, block, -1).mean(axis=(1, 3))
    return np.repeat(np.repeat(small, block, axis=0), block, axis=1)
