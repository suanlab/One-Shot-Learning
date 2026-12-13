"""fast-mandel: 파이썬 버전이 망델브로 집합의 성질을 지키는지, C 라이브러리가 있으면 같은 답을 내는지 확인합니다."""
import numpy as np
import pytest

from main import HERE, LIB, mandelbrot_py


def test_shape_and_range():
    out = mandelbrot_py(30, 20, 50)
    assert len(out) == 600 and min(out) >= 1 and max(out) == 50


def test_inside_point_never_escapes():
    # (-0.2, 0) 근처는 집합 안이라 끝까지 발산하지 않음
    w, h, it = 30, 20, 80
    out = mandelbrot_py(w, h, it)
    px, py = round((-0.2 + 2.2) / 3.0 * w), round(1.2 / 2.4 * h)
    assert out[py * w + px] == it


def test_outside_point_escapes_fast():
    out = mandelbrot_py(30, 20, 80)
    assert out[0] <= 3                    # 왼쪽 위 (-2.2, -1.2)는 바로 발산


@pytest.mark.skipif(not (HERE / LIB).exists(), reason="C 라이브러리를 아직 컴파일하지 않음 (README 참고)")
def test_c_matches_python():
    from main import load_c
    f = load_c()
    w, h, it = 40, 30, 60
    out = np.zeros(w * h, dtype=np.int32)
    f(w, h, it, out)
    assert np.array_equal(out, np.array(mandelbrot_py(w, h, it)))
