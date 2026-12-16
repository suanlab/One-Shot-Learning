# #29 컴퓨터 비전 한번에 끝내기

> 7단계 · AI 응용 분야 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/29-computer-vision/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/vision-lab/](project/vision-lab/) (`uv run main.py train`)

## 이 강의에서 만들 것
컴퓨터 비전을 한 편에 담습니다. 디지털 이미지(픽셀 · 채널 · 텐서 · 정규화)와 필터(흐림 · 선명 · Sobel 경계), 합성곱 신경망(출력 크기 · 파라미터 수 · 풀링 · 수용 영역), MLP와 CNN 비교, CNN의 계보(LeNet · AlexNet · VGG · GoogLeNet · ResNet · MobileNet · EfficientNet), 데이터 증강, 전이 학습, CNN이 보는 것(특징 맵 · Grad-CAM), 물체 검출(IoU · NMS · YOLO식 격자 검출기 · mAP), 이미지 분할(U-Net · mIoU · Dice), 비전 트랜스포머(ViT), CLIP(대조 학습 · 제로샷)까지, **개념마다 비유 한 장과 핵심 수식 한 장**, 그림과 애니메이션으로 원리를 보고 PyTorch로 직접 구현해 돌려 봅니다. 데이터는 위치 · 크기 · 각도 · 색이 제각각인 가상 도형 이미지(분류용 · 상자와 마스크가 있는 장면 · 캡션)와 scikit-learn에 들어 있는 꽃 사진입니다. 마지막에 vision-lab 프로젝트로 도형 분류기와 검출기를 학습 · 저장하고 PNG 파일을 판정합니다. Colab에서는 CIFAR-10과 이미지넷 사전 학습 ResNet-18로 바꿔 볼 수 있습니다.

## 학습 목표
1. 이미지를 숫자 배열(채널 · 높이 · 너비)로 다루고, 필터와 합성곱으로 경계 · 흐림을 만든다.
2. 합성곱 층 · 풀링의 출력 크기와 파라미터 수를 계산하고, CNN이 MLP보다 이미지에 강한 이유를 설명한다.
3. LeNet에서 ResNet · MobileNet까지 CNN 구조의 발전을 설명한다.
4. 데이터 증강과 전이 학습으로 적은 데이터에서도 좋은 모델을 만든다.
5. Grad-CAM으로 모델이 본 곳을 확인한다.
6. IoU · NMS · mAP를 이해하고 격자 검출기와 U-Net 분할 모델을 학습한다.
7. ViT와 CLIP의 원리를 설명하고 처음 보는 조합을 맞히는(제로샷) 분류를 해 본다.
8. 프레임 차이로 움직임을 찾고, 히트맵에서 관절을 골라 자세를 추정한다.

## 선수 지식
#27 딥러닝 · PyTorch, #28 자연어처리(트랜스포머 · 어텐션), #18 선형대수(가볍게).

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 사진을 읽는 신경망 | |
| 컴퓨터 비전이란 | |
| 디지털 이미지 | |
| 이미지 필터와 합성곱 | |
| 합성곱 신경망 | |
| CNN 학습하기 | |
| CNN의 계보 | |
| 데이터 증강 | |
| 전이 학습 | |
| CNN이 보는 것 | |
| 물체 검출 | |
| 이미지 분할 | |
| 비전 트랜스포머 | |
| CLIP: 그림과 글 잇기 | |
| 영상과 자세 추정 | 12분 |
| 실습: 도형 분류와 검출 | |
| 정리 | |
