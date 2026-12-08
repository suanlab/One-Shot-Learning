"""선형대수를 쓰는 작은 응용: 이미지 압축(SVD), 추천(코사인), 차원 축소(PCA)"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent


def make_image(size=128):
    """실습용 흑백 그림을 수식으로 만듭니다 (원 · 줄무늬 · 그라데이션)"""
    y, x = np.mgrid[0:size, 0:size] / size
    img = 0.35 * x + 0.15 * y                                    # 부드러운 그라데이션
    img += 0.45 * (((x - 0.32) ** 2 + (y - 0.38) ** 2) < 0.045)   # 큰 원
    img += 0.30 * (((x - 0.74) ** 2 + (y - 0.70) ** 2) < 0.020)   # 작은 원
    img += 0.20 * ((np.floor(x * 10) % 2 == 0) & (y > 0.78))       # 아래 줄무늬
    img += 0.25 * ((x > 0.58) & (x < 0.92) & (y > 0.12) & (y < 0.30))  # 네모
    return np.clip(img, 0, 1)


def svd_compress(img, k):
    """특잇값 분해로 가장 큰 k개만 남겨 다시 만듭니다. (복원 그림, 원래 대비 저장 비율)"""
    U, s, Vt = np.linalg.svd(img, full_matrices=False)
    approx = (U[:, :k] * s[:k]) @ Vt[:k]
    m, n = img.shape
    ratio = k * (m + n + 1) / (m * n)
    return np.clip(approx, 0, 1), ratio


def energy(img):
    """특잇값의 제곱 누적 비율: k개로 그림의 몇 %를 담는가"""
    s = np.linalg.svd(img, compute_uv=False)
    return np.cumsum(s ** 2) / np.sum(s ** 2)


def load_ratings(path=None):
    """data/ratings.csv → (사용자 이름, 영화 이름, 평점 행렬). 0은 아직 안 본 것"""
    path = Path(path or HERE / "data" / "ratings.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    movies = rows[0][1:]
    users = [r[0] for r in rows[1:]]
    R = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    return users, movies, R


def cosine_matrix(X):
    """행끼리의 코사인 유사도 표"""
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    Y = X / n
    return Y @ Y.T


def recommend(R, user, k=2):
    """나와 취향이 비슷한 사람(코사인)의 평점을 가중 평균해, 안 본 영화의 점수를 예측합니다"""
    S = cosine_matrix(R)
    sims = S[user].copy()
    sims[user] = 0
    seen = R[user] > 0
    w = np.clip(sims, 0, None)
    pred = (w @ R) / np.maximum(w @ (R > 0), 1e-9)
    pred[seen] = -np.inf
    order = np.argsort(-pred)[:k]
    return [(int(j), float(pred[j])) for j in order if np.isfinite(pred[j])]


def pca(X, k=2):
    """주성분 분석: 평균을 빼고 SVD → 분산이 가장 큰 k개 방향으로 투영"""
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    explained = s ** 2 / np.sum(s ** 2)
    return Xc @ Vt[:k].T, Vt[:k], explained[:k]
