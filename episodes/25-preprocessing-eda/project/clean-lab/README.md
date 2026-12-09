# clean-lab · 데이터 전처리 · EDA 실습

「데이터 전처리 · EDA 한번에 끝내기」(#25)의 실습입니다. 일부러 지저분하게 만든 중고차 매물 데이터(가상, 실제 시세 아님)를 규칙대로 정리하고, 검사하고, 누수 없이 학습 준비를 합니다.

```bash
uv sync --group dev
uv run pytest -q             # 정리 규칙이 정답 데이터와 맞는지 (7개)
uv run main.py make          # 가상 매물 2,478행 → data/raw.csv
uv run main.py clean         # 정리 기록 · 검사 결과, out/clean.csv
uv run main.py report        # EDA 그림 out/eda.png, 학습 · 평가 전처리 결과 크기
```

| 파일 | 하는 일 |
| --- | --- |
| `cleankit/data.py` | 정답 데이터(make_truth)와 문제를 심은 데이터(make_raw): 결측 · 이상값 · 중복 · 표기 · 형식 |
| `cleankit/clean.py` | 공백 · 중복 · 표기 · 주행거리 · 연식 · 날짜 · 가격 규칙, 단계마다 바뀐 행 수 기록 |
| `cleankit/checks.py` | 데이터 사전을 검사 규칙 10개로 |
| `cleankit/eda.py` | 요약 표 · 결측 지도 · 한눈에 보기 그림 |
| `cleankit/features.py` | 피처 만들기 · 학습/평가 나누기 · 전처리 파이프라인(학습 데이터로만 fit) |
