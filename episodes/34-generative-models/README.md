# #34 생성 모델 한번에 끝내기

> 7단계 · AI 응용 분야 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/34-generative-models/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/gen-lab/](project/gen-lab/) (`uv run main.py generate 세모 16`)

## 이 강의에서 만들 것
생성 모델을 한 편에 담습니다. 판별 모델과 생성 모델, 확률 분포와 maximum likelihood(Gaussian 혼합), 자기회귀 모델(PixelCNN), 오토인코더, VAE(재매개변수화 · ELBO), GAN(생성기와 판별기 · 모드 붕괴), 정규화 흐름(RealNVP), 확산 모델(DDPM), Flow Matching과 Rectified Flow, 조건부 생성과 분류기 없는 가이던스, 생성 모델 평가(Fréchet 거리 · 정밀도 · 재현율 · 암기 점검), 잠재 확산 · Flow Matching과 생성 AI의 책임까지, **개념마다 비유 한 장과 핵심 수식 한 장**, 그림으로 원리를 보고 같은 데이터로 하나씩 만들어 비교합니다. 생성 모델은 PyTorch만으로 직접 만듭니다. 데이터는 실습용으로 만든 가상 도형 그림(16 × 16 · 원 · 네모 · 세모 · 십자 6,000장)과 2차원 점 구름으로, 실제 데이터가 아닙니다. 마지막에 gen-lab 프로젝트로 원하는 도형을 그리는 생성기를 저장 · 평가해 씁니다.

## 학습 목표
1. 판별 모델과 생성 모델의 차이, maximum likelihood와 샘플링을 설명하고 Gaussian 혼합으로 점 구름을 만든다.
2. PixelCNN · 오토인코더 · VAE · GAN · 정규화 흐름 · 확산 모델을 PyTorch만으로 구현한다.
3. VAE의 ELBO와 재매개변수화, GAN의 적대적 학습과 모드 붕괴, 흐름의 변수 바꾸기를 설명한다.
4. DDPM의 잡음 더하기 · 잡음 예측 · 거꾸로 걷기를 구현하고, 분류기 없는 가이던스로 원하는 것을 만든다.
5. Flow Matching으로 곧은 길의 속도를 배우고, 정류로 길을 펴 적은 걸음으로 만든다.
6. Fréchet 거리 · 정밀도 · 재현율로 생성 모델을 평가하고, 모델별 장단점을 비교한다.
7. 잠재 확산 · Flow Matching · LLM까지 생성 AI의 흐름과 책임 있는 사용을 설명한다.

## 선수 지식
#20 확률과 통계, #27 딥러닝 · PyTorch, #29 컴퓨터 비전(합성곱 · U-Net), #31 음성 · 오디오(코덱 토큰).

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 없던 것을 만드는 모델 | |
| 생성 모델이란 | |
| 확률 분포와 maximum likelihood | |
| 자기회귀 모델 | |
| 오토인코더 | |
| VAE | |
| GAN | |
| 정규화 흐름 | |
| 확산 모델 | |
| Flow Matching | 15분 |
| 조건부 생성과 가이던스 | |
| 생성 모델 평가 | |
| 생성 AI의 지도 | |
| 실습: 도형 생성기 | |
| 정리 | |
