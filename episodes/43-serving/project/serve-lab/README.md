# serve-lab · 서빙 실험실

「LLM 서빙 · 최적화 한번에 끝내기」(#43)의 실습입니다. 가상 세계(#41과 같은 지어낸 사람들)의 문장으로 큰 모델(4층 · 327만 파라미터)과 초안 모델(1층 · 8만)을 학습하고, CPU에서 KV 캐시 · 배치 · int8 양자화 · 투기적 디코딩 · 프롬프트 캐싱의 속도를 직접 재며, 연속 배치와 KV 캐시 페이징은 잰 걸음 시간으로 모의실험합니다. PyTorch만 쓰고, 서빙 엔진이나 GPU는 필요 없습니다.

```bash
uv sync --group dev
uv run pytest -q                  # 캐시 · 배치 · 투기적 디코딩 = 그리디 결과 · 스케줄링 · 페이징 (4개)
uv run main.py train              # 큰 모델 · 초안 모델 학습 → out/ (CPU 3분 남짓)
uv run main.py write "가결은 "     # 이어 쓰기 · 첫 토큰까지 · 토큰당 시간
uv run main.py bench              # 캐시 없음 · KV 캐시 · int8 · 투기적 디코딩 · 배치 8의 토큰/초
```

| 파일 | 하는 일 |
| --- | --- |
| `servekit/generate.py` | 캐시 없음 · KV 캐시 · 배치 생성 · TTFT · TPOT · KV 캐시 크기 |
| `servekit/sched.py` | 요청 도착 · 정적 vs 연속 배치 모의실험 (처리량 · 지연 · 빈자리) |
| `servekit/quant.py` | int8 동적 양자화 · 모델 크기 |
| `servekit/spec.py` | 투기적 디코딩 (그리디 · 캐시 되감기) |
| `servekit/paged.py` | 최대 길이 예약 vs 블록 단위 페이징 |
| `servekit/prefix.py` | 공유 앞부분의 KV 캐시 재사용 (프롬프트 캐싱) |
| `servekit/model.py` · `text.py` · `train.py` | 작은 GPT · 글자 tokenizer · 학습 |
| `main.py` | train · write · bench |

GPU가 없어도 됩니다. 시간은 컴퓨터마다 다르므로 비율을 보세요.
