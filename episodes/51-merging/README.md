# #51 모델 병합 · 지속 학습 한번에 끝내기

> 9단계 · 최신 연구 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/51-merging/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/merge-lab/](project/merge-lab/) (`uv run main.py merge`)

## 이 강의에서 만들 것
따로 학습한 모델들을 가중치 공간에서 하나로 합치는 모델 병합과, 새 과제를 배울 때 옛 과제를 잊어버리는 catastrophic forgetting을 다룹니다. 같은 입력에서 서로 다른 규칙으로 답을 내는 지어낸 과제 4개를 두고, 사전 학습한 몸통을 과제마다 파인튜닝해 과제 벡터를 만든 뒤 가중치 평균 · 과제 산술 · TIES · DARE로 합치고, 선형 모드 연결로 섞어도 되는 이유를 확인합니다. 이어서 한 몸통으로 과제를 차례로 배우며 망각을 재현하고 재연 · EWC로 줄입니다. **개념마다 비유 한 장과 핵심 수식 한 장**으로 정리하고, 마지막에 merge-lab 프로젝트로 명령 한 줄씩 다시 합니다.

## 학습 목표
1. 과제 벡터를 정의하고 과제 벡터끼리의 관계를 잰다.
2. 선형 모드 연결로 같은 출발점의 모델을 섞을 수 있는 근거를 보인다.
3. 가중치 평균 · 과제 산술 · TIES · DARE를 구현하고 비교한다.
4. catastrophic forgetting을 재현하고 정답률 행렬로 정리한다.
5. 재연과 EWC로 망각을 줄이고 안정성과 유연성의 교환을 설명한다.

## 선수 지식
#26 머신러닝, #27 딥러닝 · PyTorch, #40 LLM 파인튜닝, #46 자기 지도 학습.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 모델 네 개를 하나로 | |
| 모델 병합 · 지속 학습이란 | |
| 과제 벡터 | |
| 선형 모드 연결 | |
| 가중치 평균 | |
| 과제 산술 | |
| TIES · DARE | |
| catastrophic forgetting | |
| 재연 | |
| EWC | |
| 실습: 병합 실험실 | |
| 정리 | |
