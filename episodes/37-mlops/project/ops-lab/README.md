# ops-lab · MLOps 실습

「MLOps 한번에 끝내기」(#37)의 실습입니다. 가상 통신사 고객 열두 달치(7월 요금 인상 · 10월 경쟁사 등장)로 해지 예측 모델을 만들고, MLflow로 실험 · 모델 버전을 기록하고, Optuna로 하이퍼파라미터를 찾고, 승격 기준으로 champion을 정하고, 입력을 검사해 예측하고, PSI로 드리프트를 감시합니다. MLflow는 서버 없이 `out/mlflow.db`(SQLite) 파일 하나에만 기록하고, 사용 통계 전송은 끕니다.

```bash
uv sync --group dev
uv run pytest -q                # 데이터 지문 · PSI · 서빙 검사 · 행동 시험 · 재학습 효과 (4개)
uv run main.py data             # 열두 달 요약: 해지율 · 평균 요금 · 상담 전화
uv run main.py train            # 기본 모델 학습 → 기록 · 등록 (첫 모델이면 champion)
uv run main.py tune 30          # Optuna TPE 30번(가지치기) → 도전자 등록
uv run main.py promote          # 4월 AUC +0.002 이상 · 행동 시험 통과면 champion 교체
uv run main.py predict          # champion으로 요청 예측 · 잘못된 요청 거절
uv run main.py monitor 10       # 11월 드리프트 보고서(PSI · KS)와 champion 성능
uv run mlflow ui --backend-store-uri sqlite:///out/mlflow.db   # 브라우저로 기록 보기 (내 컴퓨터 안에서만)
```

| 파일 | 하는 일 |
| --- | --- |
| `churn/data.py` | 가상 고객 데이터 (데이터 · 개념 드리프트 포함) · 데이터 지문 |
| `opskit/model.py` | 로지스틱 회귀 · Random Forest · Gradient Boosting 만들기 · 평가 |
| `opskit/tracking.py` | MLflow 설정(SQLite) · 실행 기록 · 레지스트리 등록 · 별칭 |
| `opskit/tune.py` | Optuna 격자 · 무작위 · TPE · 가지치기 |
| `opskit/serve.py` | 입력 스키마 검사 · 예측 · 지연 시간 |
| `opskit/drift.py` | PSI · KS · 드리프트 보고서 |
| `opskit/checks.py` | 데이터 시험 · 모델 행동 시험 |
| `opskit/pipeline.py` | 재학습 정책 시뮬레이션 (정답 지연 포함) |
| `main.py` | data · train · tune · promote · predict · monitor |

GPU가 없어도 됩니다. HistGradientBoosting 모델을 MLflow로 불러올 때는 직접 저장한 파일만 믿도록 `skops_trusted_types`를 지정합니다.
