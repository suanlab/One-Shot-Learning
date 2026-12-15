"""행렬: 리스트의 리스트 (행 우선)"""
from .vec import dot

EPS = 1e-12


def shape(A):
    return len(A), len(A[0])


def transpose(A):
    """전치: 행과 열을 바꿉니다"""
    return [list(col) for col in zip(*A)]


def identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def matmul(A, B):
    """행렬 곱: C[i][j] = (A의 i행) · (B의 j열)"""
    (m, k), (k2, n) = shape(A), shape(B)
    if k != k2:
        raise ValueError(f"A의 열 수({k})와 B의 행 수({k2})가 같아야 합니다")
    Bt = transpose(B)
    return [[dot(A[i], Bt[j]) for j in range(n)] for i in range(m)]


def matvec(A, x):
    return [dot(row, x) for row in A]


def _eliminate(A, b=None):
    """Gauss 소거 (부분 피벗). 위삼각 행렬, 바뀐 b, 행 교환 횟수, 피벗 열 목록을 돌려줍니다"""
    M = [list(map(float, r)) for r in A]
    y = None if b is None else list(map(float, b))
    m, n = shape(M)
    swaps, pivots, r = 0, [], 0
    for c in range(n):
        if r == m:
            break
        p = max(range(r, m), key=lambda i: abs(M[i][c]))   # 가장 큰 값을 피벗으로 (오차를 줄임)
        if abs(M[p][c]) < EPS:
            continue
        if p != r:
            M[r], M[p] = M[p], M[r]
            if y is not None:
                y[r], y[p] = y[p], y[r]
            swaps += 1
        for i in range(r + 1, m):
            f = M[i][c] / M[r][c]
            M[i] = [a - f * b for a, b in zip(M[i], M[r])]
            if y is not None:
                y[i] -= f * y[r]
        pivots.append(c)
        r += 1
    return M, y, swaps, pivots


def rank(A):
    """랭크: 소거한 뒤 남는 피벗(독립인 행)의 개수"""
    return len(_eliminate(A)[3])


def det(A):
    """행렬식: 소거한 위삼각 행렬의 대각선 곱 (행을 바꿀 때마다 부호가 바뀜)"""
    m, n = shape(A)
    if m != n:
        raise ValueError("정사각 행렬만 행렬식이 있습니다")
    U, _, swaps, pivots = _eliminate(A)
    if len(pivots) < n:
        return 0.0
    d = -1.0 if swaps % 2 else 1.0
    for i in range(n):
        d *= U[i][i]
    return d


def solve(A, b):
    """Ax = b를 Gauss 소거 + 뒤에서부터 대입으로 풉니다"""
    n = len(A)
    U, y, _, pivots = _eliminate(A, b)
    if len(pivots) < n:
        raise ValueError("해가 하나로 정해지지 않습니다 (행렬식 = 0)")
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i + 1, n))) / U[i][i]
    return x


def inverse(A):
    """역행렬: 단위 행렬의 열마다 Ax = e를 풉니다"""
    n = len(A)
    cols = [solve(A, e) for e in identity(n)]
    return transpose(cols)


def power_iteration(A, steps=100, seed=None):
    """거듭제곱법: 아무 벡터나 계속 곱하면 가장 큰 고유값의 방향으로 모입니다"""
    from .vec import norm
    n = len(A)
    x = [1.0] * n if seed is None else list(seed)
    lam = 0.0
    for _ in range(steps):
        y = matvec(A, x)
        ny = norm(y)
        if ny == 0:
            return 0.0, x
        x = [v / ny for v in y]
        lam = dot(x, matvec(A, x))   # 레일리 몫
    return lam, x
