"""행렬 실험실

    uv run main.py solve       연립방정식을 직접 만든 소거법과 NumPy로 풀어 비교
    uv run main.py compress    그림을 특잇값 분해로 압축 (compress.png 저장)
    uv run main.py recommend   비슷한 사람의 평점으로 안 본 영화 추천
"""
import sys
import time

import numpy as np

from mlab import apps, mat


def cmd_solve():
    A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]
    b = [8, -11, -3]
    x = mat.solve(A, b)
    print("직접 만든 소거법:", [round(v, 6) for v in x])
    print("NumPy          :", np.linalg.solve(A, b).round(6).tolist())
    print("행렬식:", round(mat.det(A), 6), "· 랭크:", mat.rank(A))
    n = 200
    rng = np.random.default_rng(2027)
    M, v = rng.random((n, n)).tolist(), rng.random(n).tolist()
    t = time.perf_counter(); mat.solve(M, v); t1 = time.perf_counter() - t
    t = time.perf_counter(); np.linalg.solve(M, v); t2 = time.perf_counter() - t
    print(f"{n}×{n}: 파이썬 {t1 * 1000:.0f}ms · NumPy {t2 * 1000:.1f}ms → 약 {t1 / t2:.0f}배")


def cmd_compress(out="compress.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = apps.make_image()
    ks = [1, 5, 20, 128]
    fig, axes = plt.subplots(1, len(ks), figsize=(12, 3.4))
    for ax, k in zip(axes, ks):
        a, r = apps.svd_compress(img, k)
        ax.imshow(a, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"k = {k} · 저장 {r:.0%}")
        ax.axis("off")
    fig.savefig(out, dpi=100, bbox_inches="tight")
    e = apps.energy(img)
    print(f"저장: {out}")
    for k in (1, 5, 20):
        print(f"k = {k:>3}: 정보 {e[k - 1]:.1%} · 저장 공간 {apps.svd_compress(img, k)[1]:.1%}")


def cmd_recommend(name="민준"):
    users, movies, R = apps.load_ratings()
    u = users.index(name)
    S = apps.cosine_matrix(R)
    near = sorted(((S[u, j], users[j]) for j in range(len(users)) if j != u), reverse=True)[:2]
    josa = "과" if (ord(name[-1]) - 0xAC00) % 28 else "와"   # 받침이 있으면 「과」
    print(f"{name}{josa} 취향이 비슷한 사람:", ", ".join(f"{n} ({s:.2f})" for s, n in near))
    for j, score in apps.recommend(R, u):
        print(f"  추천: {movies[j]} (예상 평점 {score:.1f})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "solve"
    {"solve": cmd_solve, "compress": cmd_compress, "recommend": cmd_recommend}.get(cmd, lambda: print(__doc__))()
