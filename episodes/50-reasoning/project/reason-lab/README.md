# reason-lab — 추론 모델 실험실

[한번에 끝내기 #50 추론 모델](../../)의 실습 프로젝트입니다. 「4*7+3*2=」처럼 한 자리 수 연산을 앞에서부터 차례로 하는 계산 사슬(10으로 나눈 나머지)을 문제로 삼아, 작은 GPT가 **생각(중간값)을 쓰고 답하는 것**과 **바로 답하는 것**을 비교하고, 검증 가능한 보상으로 **GRPO 강화 학습**을 해 봅니다. 외부 데이터나 사전 학습 가중치는 쓰지 않습니다.

```bash
uv sync --group dev
uv run pytest -q
uv run main.py cot       # 생각하고 답하기 vs 바로 답하기
uv run main.py rl        # GRPO로 생각 비율 · 정답률 올리기
uv run main.py budget    # 생각 예산
```

| 파일 | 하는 일 |
| --- | --- |
| `rsnkit/data.py` | 문제 만들기 · 풀이 형식(생각 · 바로 답) · 답 꺼내기 |
| `rsnkit/model.py` | 작은 GPT |
| `rsnkit/train.py` | 지도 학습(SFT) |
| `rsnkit/sample.py` | 풀이 생성 · 생각 예산 강제 |
| `rsnkit/verify.py` | outcome reward · 과정 확인 · 다수결 · pass@k |
| `rsnkit/rl.py` | GRPO · 거절 샘플링 파인튜닝 |
