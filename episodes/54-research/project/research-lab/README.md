# research-lab — 연구 방법 실험실

[한번에 끝내기 #54 AI 연구 방법](../../)의 실습 프로젝트입니다. 신호 특징 몇 개와 잡음 특징 여러 개로 지어낸 분류 문제에서 **지표 선택**, **기준선**, **seed에 따른 분산과 신뢰 구간**, **짝지은 검정과 여러 번 검정**, **데이터 누수**, **시험 데이터 엿보기**, **실험 기록**을 직접 재현합니다. 외부 데이터는 쓰지 않습니다.

```bash
uv sync --group dev
uv run pytest -q
uv run main.py seeds
uv run main.py leak
uv run main.py peek
uv run main.py multitest
```

| 파일 | 하는 일 |
| --- | --- |
| `rlab/data.py` | 지어낸 분류 데이터 · 순수한 잡음 데이터 |
| `rlab/models.py` | 로지스틱 회귀 · MLP · 정답률 · 균형 정답률 |
| `rlab/stats.py` | bootstrap 신뢰 구간 · 짝지은 순열 검정 · Bonferroni · 여러 번 검정 모의 실험 |
| `rlab/leak.py` | 특징 선택 누수 재현 |
| `rlab/tracker.py` | 설정 해시가 붙은 실험 기록 (JSON 한 줄) |
