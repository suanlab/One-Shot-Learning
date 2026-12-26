# ml-lab · 머신러닝 실습

「머신러닝 한번에 끝내기」(#26)의 실습입니다. #25에서 정리한 중고차 매물 데이터(가상, 실제 시세 아님)로 모델 9개(sklearn Boosting · XGBoost · LightGBM · CatBoost 포함)를 같은 교차 검증으로 비교하고, 가장 좋은 CatBoost를 튜닝해 평가 데이터로 한 번만 평가한 뒤 저장해서 예측합니다.

```bash
uv sync --group dev
uv run pytest -q             # 나누기 · 기준선보다 나은가 · 평가 · 저장과 예측 (4개)
uv run main.py compare       # 모델 9개 × 5겹 교차 검증: MAE · RMSE · R²
uv run main.py train         # CatBoost 무작위 탐색 → 평가 데이터로 최종 평가 → out/model.joblib
uv run main.py predict --brand BMW --segment 대형 --year 2016 --km 160000 --accident 있음
```

| 파일 | 하는 일 |
| --- | --- |
| `cars/` | #25 clean-lab의 가상 데이터 · 정리 규칙 · 전처리 파이프라인 |
| `mlkit/models.py` | 모델 9개(중앙값으로 찍기 · 선형 · 릿지 · KNN · Random Forest · Boosting · XGBoost · LightGBM · CatBoost), CatBoost는 범주 열을 그대로 넘기는 전용 전처리, 「전처리 → 모델」 파이프라인 + 로그 타깃 |
| `mlkit/evaluate.py` | 데이터 불러오기 · 교차 검증 비교 · 무작위 탐색 · 최종 평가 · 순열 중요도 · 오차 표 |
| `main.py` | compare · train(저장) · predict |
| `tests/test_mlkit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

규칙: 모델을 고르고 하이퍼파라미터를 정하는 일은 학습 데이터의 교차 검증으로만 하고, 평가 데이터는 마지막에 한 번만 씁니다.
