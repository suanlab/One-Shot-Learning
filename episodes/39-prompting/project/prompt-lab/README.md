# prompt-lab · 프롬프트 실험실

「프롬프트 엔지니어링 한번에 끝내기」(#39)의 실습입니다. 글자 a ~ h로 된 짧은 낱말을 뒤집고 · 정렬하고 · 첫 글자를 뽑고 · 두 번 쓰고 · 예시로 암호를 푸는 과제와 세 자리 덧셈(단계별 풀이 포함)을 작은 GPT(파라미터 약 35만 개)에 학습시킨 뒤, 모델은 그대로 두고 프롬프트만 바꿔 정답률을 비교합니다. PyTorch만 쓰고, 과제는 실행할 때 만드는 가상 문제입니다.

```bash
uv sync --group dev
uv run pytest -q                              # 과제 생성 · 글자 사전 · 답 추출 · 다수결 · 귀납 헤드 도구 (5개)
uv run main.py train                          # 학습 → out/model.pt (CPU 5분 남짓)
uv run main.py ask "[지시: 정렬] 문제 hbdc>"    # 프롬프트 그대로 넣어 보기
uv run main.py compare 정렬                    # 문제만 · 지시 · 예시 1 · 3개 · 지시+예시 정답률
uv run main.py vote 587+649 5                 # 단계별 풀이 5번 뽑아 다수결
```

| 파일 | 하는 일 |
| --- | --- |
| `tasks/data.py` | 글자 과제 · 덧셈(단계별 풀이) · 프롬프트 틀 · 학습 혼합 |
| `pkit/chars.py` | 글자 단위 tokenizer |
| `pkit/model.py` | 작은 GPT (KV 캐시) |
| `pkit/generate.py` | 그리디 · 온도 · 허용 글자만 고르는 제약 디코딩 |
| `pkit/train.py` | 매 걸음 새 문제를 뽑아 답 부분만 학습 |
| `pkit/prompting.py` | 답 추출 · 채점 · 다수결 · 정답률 |
| `pkit/induction.py` | 어텐션만 있는 모델 · 반복이 섞인 무작위 토큰 · 귀납 · 이전 토큰 점수 |
| `main.py` | train · ask · compare · vote |

GPU가 없어도 됩니다.
