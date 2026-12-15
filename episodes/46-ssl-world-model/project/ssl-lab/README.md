# ssl-lab · 자기 지도 실험실

「자기 지도 학습 · 월드 모델 한번에 끝내기」(#46)의 실습입니다. 라벨 없이 지어낸 도형 그림(16×16, 6종)만으로 인코더를 학습하는 여섯 가지 방법(오토인코더 · SimCLR · SimSiam · VICReg · MAE · JEPA)을 비교하고, 상자 속 공을 굴리는 작은 세계에서 그림만 보고 월드 모델을 학습해 상상 속에서 계획합니다. 외부 데이터 없이 PyTorch만 씁니다.

```bash
uv sync --group dev
uv run pytest -q                 # 데이터 · 손실 · 여섯 방법 · 월드 모델 (4개)
uv run main.py ssl simclr        # 사전 학습 → linear probe (ae · simclr · simsiam · vicreg · mae · jepa, 각 1분 안팎)
uv run main.py world             # 월드 모델 학습 → 상상 오차 · 계획 성공률 (2분 남짓)
```

| 파일 | 하는 일 |
| --- | --- |
| `sslkit/data.py` | 도형 그림 · 보기 바꾸기(증강) · 조각 가리기 · 공 굴리기 세계 |
| `sslkit/models.py` | 작은 CNN 인코더 · 디코더 · 투영 머리 · 예측기 · 잠재 동역학 |
| `sslkit/methods.py` | 여섯 가지 자기 지도 학습 · linear probe · kNN · 유효 차원 |
| `sslkit/world.py` | 기록 모으기 · 월드 모델 학습 · 상상 오차 · CEM 계획 |
| `main.py` | ssl · world |

GPU가 없어도 됩니다.
