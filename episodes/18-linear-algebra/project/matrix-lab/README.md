# 행렬 실험실 (matrix-lab)

「선형대수 한번에 끝내기」 실습 프로젝트입니다. 벡터 · 행렬 연산을 파이썬 리스트만으로 직접 만들고 NumPy와 결과 · 속도를 비교한 뒤, 특잇값 분해로 그림을 압축하고 코사인 유사도로 영화를 추천합니다.

```bash
uv sync --group dev
uv run pytest -q             # 직접 만든 연산이 NumPy와 같은지 검사
uv run main.py solve         # 연립방정식: 직접 만든 소거법 vs NumPy
uv run main.py compress      # 그림 압축 (compress.png)
uv run main.py recommend     # 영화 추천
```

| 파일 | 내용 |
| --- | --- |
| `mlab/vec.py` | 벡터 덧셈 · 스칼라 곱 · 내적 · 크기 · 코사인 유사도 |
| `mlab/mat.py` | 전치 · 행렬 곱 · Gauss 소거 · 행렬식 · 랭크 · 역행렬 · 거듭제곱법 |
| `mlab/apps.py` | 특잇값 분해 압축 · 추천 · 주성분 분석 |
| `data/ratings.csv` | 사용자 8명 × 영화 8편의 평점 (0은 아직 안 봄) |

ⓒ 2027 SuanLab · 이수안컴퓨터연구소 | All Rights Reserved
