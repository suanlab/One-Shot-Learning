"""벡터: 숫자 묶음 (파이썬 리스트만 씁니다)"""
import math


def add(u, v):
    """두 벡터의 합: 같은 자리끼리 더합니다"""
    if len(u) != len(v):
        raise ValueError("길이가 같아야 더할 수 있습니다")
    return [a + b for a, b in zip(u, v)]


def scale(c, v):
    """스칼라 곱: 모든 칸에 같은 수를 곱합니다"""
    return [c * a for a in v]


def dot(u, v):
    """내적: 같은 자리끼리 곱해서 모두 더합니다"""
    if len(u) != len(v):
        raise ValueError("길이가 같아야 내적을 구할 수 있습니다")
    return sum(a * b for a, b in zip(u, v))


def norm(v):
    """크기(길이): 자기 자신과의 내적의 제곱근"""
    return math.sqrt(dot(v, v))


def cosine(u, v):
    """코사인 유사도: 방향이 얼마나 비슷한가 (-1 ~ 1)"""
    nu, nv = norm(u), norm(v)
    if nu == 0 or nv == 0:
        raise ValueError("길이가 0인 벡터는 방향이 없습니다")
    return dot(u, v) / (nu * nv)
