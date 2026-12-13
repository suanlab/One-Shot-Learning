# arch-lab · 아키텍처 실험실

「효율적 아키텍처 한번에 끝내기」(#48)의 실습입니다. 같은 틀(정규화 → 토큰 믹서 → 잔차 → MLP)에 토큰을 섞는 부분만 바꿔 끼우며 소프트맥스 어텐션 · 지역 어텐션 · 선형 어텐션 · 상태 공간 모델(SSM) · 선택적 SSM(Mamba 방식)을 비교하고, MLP 자리를 전문가 혼합(MoE)으로 바꿔 봅니다. 기억 회상(열쇠-값 맞히기)과 여러 연산 섞기 과제는 모두 코드로 지어낸 것이고, PyTorch만 씁니다.

```bash
uv sync --group dev
uv run pytest -q                              # 과제 · 인과성 · MoE · 선형 어텐션의 순환 형태 (4개)
uv run main.py recall 어텐션                  # 2층 어텐션으로 기억 회상 (30초 안팎)
uv run main.py recall "선택적 SSM" 어텐션      # 하이브리드 (2분 안팎)
uv run main.py speed                          # 길이에 따른 계산 시간
```

| 파일 | 하는 일 |
| --- | --- |
| `archkit/tasks.py` | 기억 회상(MQAR) · 여러 연산 섞기 |
| `archkit/model.py` | 어텐션(지역 · GQA) · 선형 어텐션 · SSM · 선택적 SSM · MoE · 바꿔 끼우는 언어 모델 |
| `archkit/train.py` | 학습 · 시간 재기 |
| `main.py` | recall · speed |

SSM은 이해하기 쉽도록 앞에서부터 차례로 도는 파이썬 반복으로 구현해, 실제 병렬 스캔 커널보다 느립니다. GPU가 없어도 됩니다.
