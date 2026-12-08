import numpy as np
import pytest

from mlab import apps, mat, vec

rng = np.random.default_rng(0)


def test_vector_basics():
    assert vec.add([1, 2], [3, 4]) == [4, 6]
    assert vec.dot([1, 2, 3], [4, 5, 6]) == 32
    assert vec.norm([3, 4]) == 5
    assert vec.cosine([1, 0], [0, 1]) == 0
    assert vec.cosine([1, 1], [2, 2]) == pytest.approx(1)


def test_matmul_matches_numpy():
    A, B = rng.random((3, 4)), rng.random((4, 2))
    assert np.allclose(mat.matmul(A.tolist(), B.tolist()), A @ B)


def test_matmul_shape_error():
    with pytest.raises(ValueError):
        mat.matmul([[1, 2]], [[1, 2]])


def test_solve_and_inverse():
    A = rng.random((5, 5)) + 5 * np.eye(5)
    b = rng.random(5)
    assert np.allclose(mat.solve(A.tolist(), b.tolist()), np.linalg.solve(A, b))
    assert np.allclose(mat.inverse(A.tolist()), np.linalg.inv(A))


def test_det_and_rank():
    A = rng.random((4, 4))
    assert mat.det(A.tolist()) == pytest.approx(np.linalg.det(A))
    S = [[1, 2, 3], [2, 4, 6], [1, 0, 1]]   # 둘째 행 = 첫째 행 × 2
    assert mat.det(S) == 0
    assert mat.rank(S) == 2 == np.linalg.matrix_rank(S)
    with pytest.raises(ValueError):
        mat.solve(S, [1, 2, 3])


def test_power_iteration():
    A = [[2, 1], [1, 2]]
    lam, x = mat.power_iteration(A)
    assert lam == pytest.approx(3)
    assert abs(vec.cosine(x, [1, 1])) == pytest.approx(1)


def test_svd_compress():
    img = apps.make_image(64)
    full, r = apps.svd_compress(img, 64)
    assert np.allclose(full, img, atol=1e-8)
    a5, r5 = apps.svd_compress(img, 5)
    assert r5 < 0.2 and np.abs(a5 - img).mean() < 0.06
    e = apps.energy(img)
    assert e[0] > 0.7 and e[-1] == pytest.approx(1)


def test_recommend():
    users, movies, R = apps.load_ratings()
    u = users.index("민준")
    picks = [movies[j] for j, _ in apps.recommend(R, u)]
    assert picks and all(R[u, movies.index(m)] == 0 for m in picks)
    S = apps.cosine_matrix(R)
    assert S[u, users.index("서연")] > S[u, users.index("수아")]


def test_pca():
    X = rng.normal(size=(200, 3)) * [5, 1, 0.1]
    Z, comps, ex = apps.pca(X, 2)
    assert Z.shape == (200, 2) and ex[0] > 0.9
    assert abs(comps[0][0]) > 0.99
