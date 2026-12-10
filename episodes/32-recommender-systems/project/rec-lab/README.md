# rec-lab · 추천 시스템 실습

「추천 시스템 한번에 끝내기」(#32)의 실습입니다. 실습용으로 만든 가상 영화 시청 기록(사용자 1,000명 · 영화 500편 · 장르 · 인기도 · 시리즈, 실제 서비스 데이터 아님)으로, 사용자마다 마지막에 본 1편을 맞히는 시험을 치르며 여러 추천 모델을 비교하고, BPR(취향)과 SASRec(순서) 추천기를 학습해 씁니다.

```bash
uv sync --group dev
uv run pytest -q              # 분할 · 순위 지표 · kNN · MMR · BPR 학습 (4개)
uv run main.py data           # 가상 데이터 → out/ratings.csv · out/movies.csv
uv run main.py train          # BPR + SASRec → out/models.pt
uv run main.py evaluate       # 인기도 · 아이템 kNN · BPR · SASRec: HR@10 · NDCG@10 · MRR
uv run main.py recommend 11   # 사용자 11의 최근 시청과 추천 10편
uv run main.py similar 52     # 영화 52와 함께 많이 본 영화
```

| 파일 | 하는 일 |
| --- | --- |
| `movies/data.py` | 가상 영화(장르 1 ~ 2개 · 숨은 취향 · 멱법칙 인기도 · 시리즈)와 사용자 시청 순서 · 별점 |
| `rectools/data.py` | 사용자마다 마지막 1편 평가 · 그 앞 1편 검증 분할, 희소 행렬, 시청 순서 |
| `rectools/metrics.py` | HR@k · NDCG@k · MRR (본 영화 제외 전체 순위) · RMSE · 커버리지 · 새로움 · 목록 안 다양성 |
| `rectools/models.py` | 인기도 · 콘텐츠 · 아이템 kNN · 사용자 kNN · 행렬 분해 · BPR · 두 타워 · SASRec |
| `rectools/rerank.py` · `bandit.py` | MMR 재정렬 · ε-탐욕 · UCB · 톰슨 샘플링 시뮬레이션 |
| `main.py` | data · train · evaluate · recommend · similar |
| `tests/test_rectools.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 없어도 CPU로 명령마다 1분 안팎이면 끝납니다.
