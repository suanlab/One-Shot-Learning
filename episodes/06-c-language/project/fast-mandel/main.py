"""망델브로 집합을 파이썬과 C로 계산해 속도를 비교하고 그림으로 저장합니다.

먼저 C 라이브러리를 만듭니다 (README 참고):
    Linux · WSL : gcc -O3 -fopenmp -shared -fPIC -o libmandel.so mandel.c
    macOS       : cc -O3 -shared -fPIC -o libmandel.dylib mandel.c
    Windows     : gcc -O3 -fopenmp -shared -o mandel.dll mandel.c
그다음: uv run main.py
#06 C 언어 한번에 끝내기 · ⓒ 2027 SuanLab · All Rights Reserved
"""
import ctypes
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
LIB = {"win32": "mandel.dll", "darwin": "libmandel.dylib"}.get(sys.platform, "libmandel.so")


def mandelbrot_py(w, h, max_iter):
    """파이썬 버전: 점마다 몇 번 만에 발산하는지 셉니다"""
    out = [0] * (w * h)
    for py in range(h):
        for px in range(w):
            x0, y0 = -2.2 + 3.0 * px / w, -1.2 + 2.4 * py / h
            x = y = 0.0
            n = 0
            while x * x + y * y <= 4.0 and n < max_iter:
                x, y = x * x - y * y + x0, 2 * x * y + y0
                n += 1
            out[py * w + px] = n
    return out


def load_c():
    """C 라이브러리를 불러와 자료형을 알려 줍니다"""
    path = HERE / LIB
    if not path.exists():
        sys.exit(f"{LIB}이 없습니다. 먼저 README의 명령으로 mandel.c를 컴파일하세요.")
    lib = ctypes.CDLL(str(path))
    lib.mandelbrot.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, np.ctypeslib.ndpointer(np.int32, flags="C")]
    lib.mandelbrot.restype = None
    return lib.mandelbrot


def main():
    w, h, it = 600, 400, 200
    t = time.perf_counter()
    ref = np.array(mandelbrot_py(w, h, it), dtype=np.int32)
    py_time = time.perf_counter() - t
    print(f"파이썬 {py_time:.2f}초")

    mandel = load_c()
    out = np.zeros(w * h, dtype=np.int32)
    best = float("inf")
    for _ in range(5):                                  # 다섯 번 재서 가장 빠른 값
        t = time.perf_counter()
        mandel(w, h, it, out)
        best = min(best, time.perf_counter() - t)
    print(f"C      {best:.4f}초 → {py_time / best:.0f}배 빠름 (결과 같음: {np.array_equal(ref, out)})")

    W, H = 1600, 1000
    big = np.zeros(W * H, dtype=np.int32)
    mandel(W, H, 400, big)
    plt.imsave(HERE / "mandelbrot.png", np.log1p(big.reshape(H, W)), cmap="magma")
    print("mandelbrot.png를 저장했습니다")


if __name__ == "__main__":
    main()
