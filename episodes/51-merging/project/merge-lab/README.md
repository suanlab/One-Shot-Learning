# merge-lab — 모델 병합 · 지속 학습 실험실

[한번에 끝내기 #51 모델 병합 · 지속 학습](../../)의 실습 프로젝트입니다. 같은 입력에서 서로 다른 규칙으로 4가지 중 하나를 맞히는 **지어낸 과제 4개**를 두고, 사전 학습한 몸통(MLP)을 과제마다 미세 조정한 뒤 **가중치 공간에서 하나로 합치고**(평균 · 과제 산술 · TIES · DARE), 과제를 **차례로 배울 때 잊어버리는 문제**와 대책(재연 · EWC)을 봅니다. 외부 데이터나 사전 학습 가중치는 쓰지 않습니다.

```bash
uv sync --group dev
uv run pytest -q
uv run main.py merge       # 모델 병합
uv run main.py continual   # 지속 학습
```

| 파일 | 하는 일 |
| --- | --- |
| `mrgkit/data.py` | 지어낸 과제 · 사전 학습 데이터 |
| `mrgkit/model.py` | 공유 몸통 · 과제별 머리 |
| `mrgkit/train.py` | 학습 · 평가 |
| `mrgkit/merge.py` | 과제 벡터 · 평균 · 과제 산술 · TIES · DARE · 보간 |
| `mrgkit/continual.py` | 차례로 배우기 · 재연 · EWC |
