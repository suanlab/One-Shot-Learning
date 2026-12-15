# interp-lab · 해석 실험실

「LLM 해석가능성 한번에 끝내기」(#45)의 실습입니다. 지어낸 사람 64명의 도시 · 직업 · 과일과 도시가 속한 나라를 작은 GPT에 외우게 한 뒤, 모델을 열어 봅니다. 입력 기여도 · 프로빙 · logit lens · 인과 추적 · 헤드 끄기 · 희소 오토인코더 · steering 벡터 · 사실 편집(ROME 축소판)을 모두 직접 구현했습니다. 모든 사실은 지어낸 것이고, PyTorch만 씁니다.

```bash
uv sync --group dev
uv run pytest -q                        # tokenizer · 캐시와 편집 · 인과 추적 · 도구 (4개)
uv run main.py train                    # 학습 → out/model.pt (CPU 2분 남짓)
uv run main.py ask 가 윤 의 도시 는        # 다음 낱말 상위 5개
uv run main.py lens 가 윤 의 나라 는       # 층마다 1등 낱말 (logit lens)
uv run main.py trace 가 윤 의 도시 는      # 인과 추적 표 (층 × 자리)
```

| 파일 | 하는 일 |
| --- | --- |
| `world/data.py` | 가상 세계 · 낱말 tokenizer · 학습 글 · 질문 틀 |
| `ikit/model.py` | 잔차 · 어텐션 · MLP를 꺼내고(cache) 바꿀 수 있는(edit · head_mask) GPT |
| `ikit/tools.py` | 기울기 × 입력 · 적분 기울기 · logit lens · probe · 인과 추적 · 헤드 끄기 · SAE · steering · ROME |
| `ikit/train.py` | 학습 |
| `main.py` | train · ask · lens · trace |

GPU가 없어도 됩니다.
