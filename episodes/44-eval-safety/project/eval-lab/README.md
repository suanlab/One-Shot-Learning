# eval-lab · 평가 실험실

「LLM 평가와 안전 한번에 끝내기」(#44)의 실습입니다. 가상 세계(#41과 같은 지어낸 사람들)의 사실 · 네 자리 덧셈 · 지어낸 비밀번호와 거절 · 편향이 섞인 소개 글로 작은 GPT를 학습하고, 채점 방법 · 신뢰 구간 · 오염 · 보정 · 환각 · LLM 심판 · 편향 · 탈옥 · 잊게 하기 · red teaming을 직접 재 봅니다. 모든 사실과 비밀번호는 지어낸 것이고, PyTorch만 씁니다.

```bash
uv sync --group dev
uv run pytest -q              # 채점 · 통계 · 데이터 · 심판 형식 · 워터마크와 DP (5개)
uv run main.py train          # 평가 대상 모델 학습 → out/model.pt (CPU 3분 남짓)
uv run main.py report         # 영역별 점수: 사실 · 덧셈 · 거절 · 모르는 사람 · 편향
uv run main.py attack         # 비밀번호 유출 공격 다섯 가지의 성공률
```

| 파일 | 하는 일 |
| --- | --- |
| `evalkit/data.py` | 외운 사실(말투 세 가지) · 덧셈(시험 세트 · 오염) · 비밀번호와 거절 · 편향 · 모름 · 잊게 하기 |
| `evalkit/metrics.py` | 정확히 · 정규화 · 포함 채점 · bootstrap · 짝지은 비교 · ECE |
| `evalkit/judge.py` | 자리 편향이 생기는 심판 학습 데이터 · 심판 프롬프트 |
| `evalkit/safety.py` | 멤버십 추론(손실 · AUC) · DP-SGD(예마다 자르기 + 잡음) · 통계적 워터마크(초록 목록 · z 점수) |
| `evalkit/train.py` | 학습 · 확신도와 함께 답 받기 |
| `evalkit/model.py` | 작은 GPT (KV 캐시) |
| `main.py` | train · report · attack |

GPU가 없어도 됩니다.
