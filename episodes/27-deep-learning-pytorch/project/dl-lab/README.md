# dl-lab · 딥러닝 실습

「딥러닝 · PyTorch 한번에 끝내기」(#27)의 실습입니다. scikit-learn에 들어 있는 손글씨 숫자(8×8)로 다층 신경망 분류기를 학습 · 평가 · 저장하고, #25에서 정리한 중고차 매물 데이터(가상, 실제 시세 아님)로 범주를 임베딩하는 값 예측 신경망을 만들어 #26과 같은 평가 데이터로 비교합니다.

```bash
uv sync --group dev
uv run pytest -q             # 모양 · 자동 미분 · 학습이 되는가 · 저장과 불러오기 (4개)
uv run main.py digits        # 손글씨 숫자 분류기: 학습 → 평가 → out/digits.pt
uv run main.py cars          # 중고차 값 신경망: 학습 → 평가 (MAE · R² · MAPE) → out/cars.pt
uv run main.py predict --brand BMW --segment 대형 --year 2016 --km 160000 --accident 있음
```

| 파일 | 하는 일 |
| --- | --- |
| `cars/` | #25 clean-lab의 가상 데이터 · 정리 규칙 |
| `dlkit/data.py` | seed 고정, 숫자 → 텐서 · DataLoader, 중고차 → 숫자 표준화 + 범주 번호(CarEncoder) · Dataset · DataLoader |
| `dlkit/models.py` | MLP(선형 → 배치 정규화 → ReLU → 드롭아웃), CarNet(범주 임베딩 + MLP) |
| `dlkit/train.py` | AdamW + 코사인 스케줄 + 기울기 자르기 + 조기 종료 학습 루프, 평가 · 예측 · 회귀 지표 |
| `main.py` | digits · cars(학습 · 저장) · predict |
| `tests/test_dlkit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 있으면 자동으로 씁니다. 없어도 CPU로 몇 초 ~ 1분이면 끝납니다.
