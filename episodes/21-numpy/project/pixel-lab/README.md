# 이미지 편집기 (pixel-lab)

「NumPy 한번에 끝내기」 실습 프로젝트입니다. 사진은 (높이, 너비, 3) 모양의 숫자 배열입니다. 흑백 · 밝기 · 대비 · 세피아 · 뒤집기 · 회전 · 모자이크 · 흐리게 · 선명하게 · 윤곽선 · 색 줄이기(k-평균) · 히스토그램 평활화를 **파이썬 반복문 없이 NumPy 배열 연산만으로** 만들고, 반복문으로 짠 것과 결과 · 속도를 비교합니다.

```bash
uv sync --group dev
uv run pytest -q                                  # 배열 연산 = 반복문 · 수학적 성질 검사
uv run main.py info                               # 사진의 모양 · 자료형 · 채널 평균
uv run main.py demo                               # 효과 12가지를 out/ 에 저장
uv run main.py edit data/sample.png out.png gray blur bright+0.1
uv run main.py bench                              # 반복문 vs NumPy 속도
```

| 파일 | 내용 | 쓰는 NumPy |
| --- | --- | --- |
| `pixlab/io.py` | 사진 읽기 · 저장, 실습용 풍경 그리기 | 브로드캐스팅 · 불리언 마스크 |
| `pixlab/adjust.py` | 흑백 · 밝기 · 대비 · 감마 · 세피아 · 히스토그램 평활화 | `@` · `clip` · `histogram` · `cumsum` · `interp` |
| `pixlab/geometry.py` | 뒤집기 · 회전 · 자르기 · 크기 바꾸기 · 모자이크 | 슬라이싱(뷰) · 팬시 인덱싱 · `reshape` |
| `pixlab/filters.py` | 흐리게 · 선명하게 · Sobel 윤곽선 (합성곱) | `sliding_window_view` · `einsum` |
| `pixlab/color.py` | 포스터화 · k-평균 대표색 · 채널 히스토그램 | 브로드캐스팅 거리 · `argmin` |
| `data/sample.png` | 실습용으로 NumPy로 그린 풍경 사진 | |

내 사진을 넣으려면 `uv run main.py edit 내사진.jpg 결과.png sepia sharpen`처럼 씁니다.

ⓒ 2027 SuanLab · 이수안컴퓨터연구소 | All Rights Reserved
