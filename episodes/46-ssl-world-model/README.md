# #46 자기 지도 학습 · 월드 모델 한번에 끝내기

> 9단계 · 최신 연구 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/46-ssl-world-model/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/ssl-lab/](project/ssl-lab/) (`uv run main.py world`)

## 이 강의에서 만들 것
라벨 없이 데이터 자체에서 배우는 자기 지도 학습과, 세상이 어떻게 움직이는지 예측하는 월드 모델을 다룹니다. 지어낸 도형 그림 6천 장으로 오토인코더 · SimCLR · SimSiam · VICReg · MAE · JEPA를 같은 인코더 · 같은 걸음 수로 처음부터 학습해 linear probe · kNN · 유효 차원으로 비교하고, 표현 붕괴를 직접 일으켜 막아 봅니다. 이어서 상자 속 공을 굴리는 세계에서 그림만 보고 잠재 동역학을 배우는 월드 모델을 만들고, 그 안에서 CEM으로 계획해 목표 그림까지 공을 옮깁니다. **개념마다 비유 한 장과 핵심 수식 한 장**으로 정리하고, 마지막에 ssl-lab 프로젝트로 명령 한 줄씩 다시 합니다.

## 학습 목표
1. 자기 지도 학습의 사전 과제(복원 · 대조 · 예측)를 구분하고 원리를 설명한다.
2. 대조 학습(InfoNCE)을 구현하고 증강의 역할을 말한다.
3. 표현 붕괴를 관찰하고 정지 기울기 · 분산 · 공분산 규제로 막는다.
4. MAE와 JEPA의 차이를 설명한다.
5. linear probe · kNN · 유효 차원으로 표현을 평가한다.
6. 잠재 동역학 월드 모델을 만들고 CEM · MPC로 계획한다.

## 선수 지식
#27 딥러닝 · PyTorch, #29 컴퓨터 비전, #34 생성 모델, #35 강화 학습.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 라벨 60개로 무엇을 할 수 있나 | |
| 자기 지도 학습이란 | |
| 오토인코더 | |
| 대조 학습 | |
| 붕괴와 비대조 학습 | |
| Masked Autoencoder | |
| JEPA | |
| 표현 평가 | |
| 월드 모델이란 | |
| 잠재 동역학 | |
| 상상 속 계획 | |
| 실습: 자기 지도 실험실 | |
| 정리 | |
