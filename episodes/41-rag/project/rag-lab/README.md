# rag-lab · RAG 실험실

「RAG 한번에 끝내기」(#41)의 실습입니다. 지어낸 사람 130명(사는 도시 · 직업 · 과일 · 취미 · 태어난 해)의 문서를 나누고, 글자 바이그램 BM25 · 대조 학습한 해시 임베딩 · IVF 인덱스 · 하이브리드(RRF) · 다시 순위 매기기로 찾은 뒤, 번호 붙인 문서를 읽고 「답 [근거 번호]」 또는 「모름」으로 답하는 작은 GPT로 RAG를 처음부터 만듭니다. PyTorch · numpy만 쓰고, 내려받는 데이터나 사전 학습 모델은 없습니다.

```bash
uv sync --group dev
uv run pytest -q                            # 조사 · 조각 나누기 · BM25 · RRF · tokenizer (4개)
uv run main.py build                        # 임베딩 모델 · 읽는 모델 학습 → out/ (CPU 3분 남짓)
uv run main.py search "타빈의 거주지는?"       # BM25 · 임베딩 · 하이브리드 1 ~ 3등 비교
uv run main.py ask "타빈의 거주지는?"          # 검색 → 읽기 → 답과 근거 문장
uv run main.py eval dense                   # 시험용 40명(600문제)으로 정답률 (bm25 · dense · hybrid)
```

| 파일 | 하는 일 |
| --- | --- |
| `world/data.py` | 가상 세계 · 문서 · 같은 뜻 다른 말 질문 · 학습용 90명 / 시험용 40명 |
| `ragkit/chunk.py` | 문장 단위 · 문장 묶기(겹침) · 글자 수로 나누기 |
| `ragkit/bm25.py` | 글자 바이그램 BM25 |
| `ragkit/dense.py` · `index.py` | 해시 임베딩 + 대조 학습(InfoNCE) · Flat · IVF 인덱스 |
| `ragkit/retrieve.py` · `rerank.py` | 하이브리드(RRF) · 다시 순위 매기기(로지스틱 회귀) |
| `ragkit/reader.py` · `model.py` | 읽는 GPT (이름은 토큰 하나) · 답 + 근거 번호 · 모름 |
| `ragkit/pipeline.py` · `evaluate.py` | RAG 한 줄 실행 · 근거 검증 · Recall@k · MRR |
| `main.py` | build · search · ask · eval |

GPU가 없어도 됩니다.
