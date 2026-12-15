# gen-lab · 생성 모델 실습

「생성 모델 한번에 끝내기」(#34)의 실습입니다. 실습용으로 만든 가상 도형 그림(16 × 16 · 원 · 네모 · 세모 · 십자 6,000장, 실제 데이터 아님)으로 VAE와 조건부 확산 모델을 학습하고, 원하는 도형을 그려 PNG로 저장하고, 품질과 다양성을 평가합니다. 생성 모델은 PyTorch만으로 직접 만들었습니다(PixelCNN · VAE · GAN · RealNVP · DDPM).

```bash
uv sync --group dev
uv run pytest -q                 # 데이터 · PixelCNN 마스크 · 흐름의 역변환 · 2차원 확산 (4개)
uv run main.py data              # 가상 도형 → out/real.png
uv run main.py train             # VAE + 조건부 확산 모델 → out/models.pt (CPU 5분 안팎)
uv run main.py generate 세모 16  # 「세모」 16장 → out/세모.png
uv run main.py evaluate          # 진짜 · VAE · 확산(가이던스 0 · 1 · 3): Fréchet 거리 · 부류 정확도
```

| 파일 | 하는 일 |
| --- | --- |
| `shapes/data.py` | 가상 도형 그림(위치 · 크기 · 굵기 · 기울기가 조금씩 다름)과 2차원 점 구름(두 달 · 나선 · 고리 · Gaussian 8개) |
| `genkit/models.py` | PixelCNN · 오토인코더 · VAE · GAN · RealNVP · DDPM(작은 U-Net · 분류기 없는 가이던스) · 판정용 분류기 |
| `genkit/train.py` | 모델별 학습 루프 · Fréchet 거리 · 정밀도 · 재현율 |
| `main.py` | data · train · generate · evaluate |
| `tests/test_genkit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 없어도 됩니다. `train`만 CPU로 5분 안팎이고, 나머지 명령은 1분 안에 끝납니다.
