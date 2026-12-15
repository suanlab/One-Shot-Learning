# A/B 테스트 분석기 (ab-lab)

「확률과 통계 한번에 끝내기」 실습 프로젝트입니다. 평균 · 중앙값 · 분산 · 상관계수 · 정규 분포 · 신뢰구간 · 가설 검정 · Bayes 정리 · 엔트로피를 파이썬 기본 문법만으로 직접 만들고, 파이썬 표준 라이브러리 `statistics`와 결과를 맞춰 봅니다. 그리고 버튼 A와 B 중 어느 쪽이 클릭을 더 받는지 A/B 테스트를 분석합니다.

```bash
uv sync --group dev
uv run pytest -q             # 직접 만든 통계 = statistics 모듈인지 검사
uv run main.py abtest        # A/B 테스트: z 검정 · bootstrap · Bayes
uv run main.py bayes         # 양성일 때 진짜 병일 확률
uv run main.py simulate      # 주사위 평균으로 중심극한정리
```

| 파일 | 내용 |
| --- | --- |
| `abstat/describe.py` | 평균 · 중앙값 · 분산 · 분위수 · 상관계수 · 회귀 직선 |
| `abstat/dist.py` | 이항 · 정규 분포, 엔트로피 · 교차 엔트로피 · KL · softmax |
| `abstat/infer.py` | 신뢰구간 · bootstrap · 두 비율 z 검정 · 순열 검정 · Bayes |
| `abstat/data.py` | 실습용 A/B 기록을 만들고 읽기 |
| `data/ab_test.csv` | 방문자 10,000명의 그룹 · 클릭 · 머문 시간 (실습용으로 만든 데이터) |

ⓒ 2027 SuanLab · 이수안컴퓨터연구소 | All Rights Reserved
