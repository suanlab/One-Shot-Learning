# mm-lab · 멀티모달 실습

「멀티모달 한번에 끝내기」(#36)의 실습입니다. 실행할 때 만드는 가상 데이터(32 × 32 색 도형 그림 · 한국어 설명 · 질문과 답)로 CLIP(대조 학습) · 제로샷 분류 · 글 ↔ 그림 검색 · VQA(질문만 · 그림만 · 이어 붙이기 · 교차 어텐션) · 캡셔너 · 시각 언어 모델(LLaVA 축소판) · 글 → 그림 디코더를 직접 학습시킵니다. 모델은 PyTorch만으로 만들었고, 내려받는 데이터나 사전 학습 가중치는 없습니다.

```bash
uv sync --group dev
uv run pytest -q                # 데이터 · 낱말 사전 · 모델 입출력 크기 · CLIP 짧은 학습 · VLM (5개)
uv run main.py data             # 그림 · 설명 · 질문 예시 8개 → out/data.png
uv run main.py train            # CLIP 학습 → out/clip.pt (CPU 40초 안팎)
uv run main.py search 빨간 원    # 글과 가장 가까운 시험 그림 8장 → out/search.png
uv run main.py classify         # 제로샷: 낱말 하나로 색 · 모양 맞히기
uv run main.py evaluate         # 글 → 그림 검색: 위 k개 안에 설명이 똑같은 그림이 있는 비율
```

| 파일 | 하는 일 |
| --- | --- |
| `scenes/data.py` | 색 도형 그림 그리기 · 설명 · 질문과 답 만들기 · 「있나?」 질문(환각 실험) · 낱말 사전 |
| `mmkit/models.py` | 그림 인코더(CNN + 최대 풀링) · 글 인코더(트랜스포머) · CLIP · VQA · 캡셔너 · 시각 언어 모델(그림 토큰 + 프로젝터 + 인과 트랜스포머) · 글 → 그림 디코더 |
| `mmkit/train.py` | 대조 학습 · 분류 학습 · 캡셔너 · VLM(답 자리만 손실) · 디코더 학습 · 임베딩 · Recall@k |
| `main.py` | data · train · search · classify · evaluate |
| `tests/test_mmkit.py` | 실습이 깨지지 않았는지 확인하는 테스트 5개 |

GPU가 없어도 됩니다.
