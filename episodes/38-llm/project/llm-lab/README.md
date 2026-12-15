# llm-lab · 미니 GPT 실습

「LLM 한번에 끝내기」(#38)의 실습입니다. 지어낸 세계(사람 48명 · 도시 12곳 · 나라 4곳 · 간단한 셈)의 한국어 글로 BPE tokenizer, 작은 GPT(파라미터 약 38만 개), 사전 학습, SFT, 선호 학습(DPO)을 처음부터 만듭니다. PyTorch만 쓰고, 내려받는 데이터나 사전 학습 가중치는 없습니다.

```bash
uv sync --group dev
uv run pytest -q                        # tokenizer 왕복 · 인과 마스크 · KV 캐시 · 작은 학습 · 디코딩 · 보상 모델 (5개)
uv run main.py data                     # 가상 세계 요약과 사전 학습 문서 예시
uv run main.py tokenize 가결은 물결시에 산다.   # BPE로 자른 토큰과 번호
uv run main.py pretrain                 # 사전 학습 → out/base.pt (CPU 40초 안팎)
uv run main.py sft                      # 36명의 질문 · 답으로 SFT → out/sft.pt
uv run main.py ask 카별은 어디에 사나요?     # 지시 학습 때 못 본 사람에 대해 질문
uv run main.py sample 가결은 0.8         # 사전 학습 모델로 이어 쓰기 (온도 0.8)
```

| 파일 | 하는 일 |
| --- | --- |
| `world/data.py` | 가상 세계 · 사전 학습 문서 · 질문과 답 · 사전 학습에서 뺀 셈 · 세계에 없는 사람 |
| `llmkit/bpe.py` | 글자 단위 BPE tokenizer |
| `llmkit/model.py` | GPT: 토큰 · 위치 임베딩, 마스크 셀프 어텐션, 블록, KV 캐시 |
| `llmkit/train.py` | 사전 학습(문서 묶기) · SFT(답 부분만 손실) |
| `llmkit/generate.py` | 그리디 · 온도 · top-k · top-p 디코딩 |
| `llmkit/align.py` | DPO (고른 답의 likelihood 항을 더하는 RPO 선택) · 보상 모델(Bradley–Terry) |
| `llmkit/probe.py` | 후보 문장의 로그 확률로 지식 확인 |
| `main.py` | data · tokenize · pretrain · sft · ask · sample |

GPU가 없어도 됩니다.
