# diffusion-lab — 확산 언어 모델 실험실

[한번에 끝내기 #49 확산 언어 모델](../../)의 실습 프로젝트입니다. 「aa+bb=ccc」 덧셈 문장을 작은 언어로 삼아, 같은 크기의 트랜스포머를 **자기 회귀(다음 토큰 예측)**와 **마스크 확산(가린 토큰 맞히기)**으로 학습하고 생성 방식을 비교합니다. 외부 데이터나 사전 학습 가중치는 쓰지 않습니다.

```bash
uv sync --group dev
uv run pytest -q
uv run main.py compare   # AR vs 확산: 맞는 문장 비율 · 생성 시간 (빨리 보려면 compare 500)
uv run main.py steps     # 확산: 단계 수 · 채우는 순서에 따른 품질
uv run main.py infill    # 가운데 채우기
```

| 파일 | 하는 일 |
| --- | --- |
| `dlmkit/data.py` | 덧셈 문장 만들기 · 검사 |
| `dlmkit/model.py` | 인과(AR) · 양방향(확산) 트랜스포머 |
| `dlmkit/train.py` | 다음 토큰 손실 · 마스크 확산 손실 |
| `dlmkit/sample.py` | AR 생성 · 확산 생성(무작위 · 확신 순서, 채우기) |
