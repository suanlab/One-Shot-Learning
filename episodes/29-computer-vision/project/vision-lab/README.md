# vision-lab · 컴퓨터 비전 실습

「컴퓨터 비전 한번에 끝내기」(#29)의 실습입니다. 위치 · 크기 · 각도 · 색이 제각각인 가상 도형 이미지(실제 사진 아님)로 작은 CNN 분류기를 학습 · 저장해 PNG 파일을 판정하고, 도형이 여러 개인 장면에서 YOLO식 격자 검출기를 학습해 mAP로 평가합니다. 노트북에서는 같은 도구로 ResNet · ViT · U-Net · 작은 CLIP까지 다룹니다.

```bash
uv sync --group dev
uv run pytest -q             # 데이터 · 모델 모양 · IoU · NMS · CNN 학습 (4개)
uv run main.py train         # 작은 CNN 도형 분류기 → out/cnn.pt
uv run main.py sample        # 예시 PNG 8장 → out/samples/
uv run main.py predict out/samples/0.png out/samples/1.png
uv run main.py detect        # 격자 검출기 학습 → 종류별 AP · mAP@0.5 · out/detector.pt
```

| 파일 | 하는 일 |
| --- | --- |
| `shapes/data.py` | 가상 도형 이미지(원 · 네모 · 세모 · 별, 전이 학습용 새 도형 넷) · 장면(상자 · 분할 마스크) · 캡션 |
| `visionkit/data.py` | 배열 → 텐서 · 정규화 · DataLoader · 증강(뒤집기 · 회전 · 이동) |
| `visionkit/models.py` | MLP · SmallCNN · TinyResNet · ViT · U-Net · GridDetector · TinyCLIP |
| `visionkit/detect.py` | IoU · NMS · 격자 정답 만들기 · 예측 풀기 · AP |
| `visionkit/train.py` | AdamW + 코사인 스케줄 + 기울기 자르기 + 조기 종료 (증강 포함) |
| `main.py` | train · sample · predict · detect |
| `tests/test_visionkit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 없어도 CPU로 명령마다 1분 안팎이면 끝납니다.
