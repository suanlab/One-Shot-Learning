# fast-mandel: 파이썬에서 C 함수로 계산 빠르게 하기

망델브로 집합을 파이썬과 C로 똑같이 계산해 속도를 비교합니다. 느린 이중 반복만 C 함수(`mandel.c`)로 만들고, 파이썬에서 `ctypes`로 불러 씁니다.

## 1. C 함수를 공유 라이브러리로 컴파일
| 운영체제 | 명령 |
| --- | --- |
| Linux · WSL | `gcc -O3 -fopenmp -shared -fPIC -o libmandel.so mandel.c` |
| macOS | `cc -O3 -shared -fPIC -o libmandel.dylib mandel.c` (기본 clang에는 OpenMP가 없어 코어 하나로) |
| Windows (MSYS2 gcc) | `gcc -O3 -fopenmp -shared -o mandel.dll mandel.c` |

- `-shared -fPIC`: 실행 파일이 아니라 다른 프로그램이 불러 쓰는 라이브러리로
- `-O3`: 최적화, `-fopenmp`: `#pragma omp parallel for`로 코어 여러 개 사용

## 2. 비교 실행
```bash
uv run main.py
```
파이썬과 C의 시간, 몇 배 빠른지, 결과가 같은지를 출력하고 `mandelbrot.png`(1600×1000)를 저장합니다. 코어가 많은 컴퓨터일수록 차이가 커집니다.

#06 C 언어 한번에 끝내기 실습 · ⓒ 2027 [SuanLab](https://suanlab.com) · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) | All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
