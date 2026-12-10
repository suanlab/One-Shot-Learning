# timeseries-lab · 시계열 실습

「시계열 한번에 끝내기」(#30)의 실습입니다. 실습용으로 만든 가상 시간별 전력 수요 2년치(기온 · 공휴일 · 이상치 포함, 실제 데이터 아님)로, 지난 1주(168시간)를 보고 다음 24시간을 예측하는 모델을 학습 · 저장하고, 평가 60일을 「1주 전 같은 시각」 기준선과 롤링 백테스트로 비교합니다. 이동 z-점수로 이상치도 찾습니다.

```bash
uv sync --group dev
uv run pytest -q             # 분할 · 창 · 지표 · 모델 모양 · 인과성 · DLinear 학습 (4개)
uv run main.py data          # 가상 데이터 → out/demand.csv
uv run main.py train         # PatchTST (다른 모델: uv run main.py train dlinear | tcn | lstm | mlp) → out/model.pt
uv run main.py backtest      # 평가 60일: 기준선 vs 모델 (MAE · RMSE · MAPE · MASE)
uv run main.py forecast      # 마지막 1주 → 다음 24시간 → out/forecast.csv
uv run main.py detect        # 이동 z-점수 이상 탐지 → 정밀도 · 재현율
```

| 파일 | 하는 일 |
| --- | --- |
| `demand/data.py` | 가상 시간별 전력 수요(추세 · 하루 모양 · 주말 · 공휴일 · 기온 U자 · AR 잡음 · 이상치) |
| `tskit/data.py` | 시간 순서 분할 · 학습 구간 기준 정규화 · 슬라이딩 창 · DataLoader |
| `tskit/metrics.py` | MAE · RMSE · MAPE · sMAPE · MASE |
| `tskit/baselines.py` | 순진 · 계절 순진 · 평균 · 표류 예측, 롤링 원점 백테스트 |
| `tskit/features.py` | 매일 자정 예측용 시차 · 이동 평균 · 달력 · 기온 특징, 신경망 입력 채널 |
| `tskit/models.py` | MLP · LSTM · TCN(팽창 인과 합성곱) · DLinear · PatchTST |
| `tskit/train.py` | AdamW + 코사인 스케줄 + 기울기 자르기 + 조기 종료 (회귀) |
| `tskit/anomaly.py` | 이동 z-점수(중앙값 · MAD) · 잔차 z-점수 · 사건 단위 정밀도 · 재현율 |
| `main.py` | data · train · backtest · forecast · detect |
| `tests/test_tskit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 없어도 CPU로 명령마다 1분 안팎이면 끝납니다.
