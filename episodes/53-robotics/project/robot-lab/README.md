# robot-lab — 로봇 · 체화 AI 실험실

[한번에 끝내기 #53 로봇 · 체화 AI](../../)의 실습 프로젝트입니다. 평면 위의 점 로봇이 출발점에서 목표까지 가는 작은 시뮬레이션으로 **행동 복제**, **DAgger**, 두 갈래 시범과 **확산 정책**, **행동 덩어리**, 그림과 지시문으로 움직이는 **작은 VLA**, **월드 모델로 계획**하기를 직접 해 봅니다. 외부 데이터나 사전 학습 가중치는 쓰지 않습니다.

```bash
uv sync --group dev
uv run pytest -q
uv run main.py dagger
uv run main.py diffusion
uv run main.py vla
uv run main.py plan
```

| 파일 | 하는 일 |
| --- | --- |
| `robokit/env.py` | 점 로봇 판(물살 · 밀림 · 장애물) · 굴리기 |
| `robokit/expert.py` | 전문가 시범 (장애물을 위 · 아래로) |
| `robokit/policy.py` | 행동 복제 MLP · 확산 정책 |
| `robokit/dagger.py` | DAgger |
| `robokit/vla.py` | 그림 + 지시문 → 행동 |
| `robokit/worldmodel.py` | 동역학 학습 · CEM 계획 |
