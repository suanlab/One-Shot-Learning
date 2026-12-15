# rl-lab · 강화 학습 실습

「강화 학습 한번에 끝내기」(#35)의 실습입니다. 격자 세계(미로 · 절벽)에서 가치 반복 · 정책 반복 · Monte Carlo · TD · SARSA · Q-러닝을, Gymnasium의 카트폴에서 DQN · REINFORCE · PPO를, 장난감 답변 고르기에서 RLHF(보상 모델 · KL · DPO)를 직접 해 봅니다. 알고리즘은 NumPy와 PyTorch만으로 만들었습니다.

```bash
uv sync --group dev
uv run pytest -q                # 전이 확률 · 가치 반복 = 정책 반복 · 절벽 걷기 · PPO와 보상 모델 (4개)
uv run main.py grid maze 0.2    # 미끄러짐 20%인 미로의 최적 정책 (화살표 지도)
uv run main.py train            # 카트폴을 PPO로 학습 → out/ppo.pt (CPU 30초 안팎)
uv run main.py evaluate         # 무작위 · PPO: 10판 평균 점수 (최대 500)
uv run main.py play 3           # 한 판을 실행해 막대 각도 · 수레 위치 → out/play.png
```

| 파일 | 하는 일 |
| --- | --- |
| `worlds/grid.py` | 미로 · 절벽 격자 세계 (미끄러짐 · 보너스 칸 · 잠재 기반 보상, 동적 계획법용 전이 확률 P) |
| `rlkit/tabular.py` | 정책 평가 · 가치 반복 · 정책 반복 · Monte Carlo · TD(0) · SARSA · Q-러닝 |
| `rlkit/deep.py` | DQN(경험 재생 · 목표 신경망 · Double) · REINFORCE(기준선) · PPO(GAE · 자르기) |
| `rlkit/rlhf.py` | 쌍 비교 보상 모델 · KL 벌점 정책 · DPO (평가자의 길이 편향 포함) |
| `main.py` | grid · train · evaluate · play |
| `tests/test_rlkit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 없어도 됩니다.
