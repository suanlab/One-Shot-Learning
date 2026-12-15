# nlp-lab · 자연어처리 실습

「자연어처리 한번에 끝내기」(#28)의 실습입니다. 측면(연기 · 스토리 …) · 평가어 · 부정 · 대조(`-지만` · 「하지만」)를 섞어 만든 가상 영화 리뷰(실제 리뷰 아님)로 TF-IDF · 양방향 GRU · 트랜스포머 분류기를 같은 평가 데이터로 비교하고, 감성 분류기를 저장해 새 문장을 판정하며, 글자 단위 미니 GPT로 리뷰를 써 봅니다.

```bash
uv sync --group dev
uv run pytest -q             # 데이터 · tokenizer · 어텐션 · 분류기 학습 · GPT 모양 (4개)
uv run main.py compare       # TF-IDF(단어 · 1 ~ 2개) · 양방향 GRU · 트랜스포머: 전체 · 대조 문장 정확도
uv run main.py train         # 양방향 GRU 감성 분류기 → out/sentiment.pt
uv run main.py predict "배우 연기는 좋았지만 결말이 지루했다"
uv run main.py gpt           # 글자 단위 미니 GPT 학습 → out/gpt.pt, 새 리뷰 쓰기
```

| 파일 | 하는 일 |
| --- | --- |
| `reviews/data.py` | 가상 리뷰 만들기(단문 · 나열 · 대조 · 총평, 레이블 잡음 3%) · 숫자 → 한글 읽기 쌍 |
| `nlpkit/text.py` | 정규화 · 어절 · 글자 · BPE 토큰화 · 어휘 사전 · 패딩 |
| `nlpkit/data.py` | 학습 · 검증 · 평가 나누기, DataLoader |
| `nlpkit/models.py` | RNN · LSTM · GRU 분류기, 어텐션 seq2seq, multi-head 셀프 어텐션 · 트랜스포머 블록 · 분류기, 미니 GPT, skip-gram |
| `nlpkit/train.py` | AdamW + 코사인 스케줄 + 기울기 자르기 + 조기 종료, 언어 모델 손실 |
| `main.py` | compare · train(저장) · predict · gpt |
| `tests/test_nlpkit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 있으면 더 빠르지만, CPU로도 명령마다 1분 안팎이면 끝납니다.
