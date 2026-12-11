# agent-lab · 에이전트 실험실

「AI 에이전트 한번에 끝내기」(#42)의 실습입니다. #41과 같은 가상 세계(지어낸 사람 130명)에서, 「행동: 조회[이름,속성]」 · 「계산[식]」 · 「삭제[이름]」 · 「답[내용]」을 한 줄씩 쓰는 작은 GPT 에이전트를 모범 기록으로 학습시키고, 프로그램이 행동을 실행해 「관찰:」을 돌려주는 ReAct 반복으로 여러 단계 질문을 풉니다. PyTorch만 쓰고, 상용 LLM이나 내려받는 모델은 없습니다.

```bash
uv sync --group dev
uv run pytest -q                                   # 행동 해석 · 계산기 · 권한 가드 · 모범 기록 · 반복 종료 (4개)
uv run main.py train                               # 에이전트 학습 → out/agent.pt (CPU 5분 남짓)
uv run main.py ask "타빈과 차담의 나이를 더하면?"      # 행동 · 관찰 기록과 답
uv run main.py eval                                # 시험용 40명으로 과제 다섯 가지의 성공률
```

| 파일 | 하는 일 |
| --- | --- |
| `agentkit/tools.py` | 조회 · 계산 · 삭제 · 답 · 행동 해석 · 일시 오류 · 권한 가드 |
| `agentkit/tasks.py` | 과제 다섯(사실 · 나이 · 누가 먼저 · 같은 도시 · 나이 더하기) · 모범 기록 · 기억 · 계산 없음 |
| `agentkit/agent.py` | 이름은 토큰 하나 · 행동 줄만 학습 · ReAct 반복(최대 걸음) |
| `agentkit/model.py` | 작은 GPT (KV 캐시) |
| `world/data.py` | 가상 세계 (#41과 같음) |
| `main.py` | train · ask · eval |

GPU가 없어도 됩니다.
