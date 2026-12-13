# science-lab — AI for Science 실험실

[한번에 끝내기 #52 AI for Science](../../)의 실습 프로젝트입니다. 지어낸 과학 데이터로 **기하 신경망**(회전 · 순서에 불변인 입자 에너지 모델), **신경 연산자**(버거스 방정식의 푸리에 신경 연산자), **대리 모델**(공기 저항 포물선 시뮬레이터 대신하기와 역설계), **물리 정보 신경망**(감쇠 진동)을 직접 만들어 봅니다. 외부 데이터나 사전 학습 가중치는 쓰지 않습니다.

```bash
uv sync --group dev
uv run pytest -q
uv run main.py particles
uv run main.py operator
uv run main.py surrogate
uv run main.py pinn
```

| 파일 | 하는 일 |
| --- | --- |
| `sciml/particles.py` · `geo.py` | 입자계 에너지 · 힘, 좌표 MLP · 거리 기반 PairNet |
| `sciml/burgers.py` · `neuralop.py` | 버거스 방정식 풀이기, FNO · CNN |
| `sciml/projectile.py` | 포물선 시뮬레이터 · 대리 모델 · 역설계 |
| `sciml/pinn.py` | 물리 정보 신경망 |
