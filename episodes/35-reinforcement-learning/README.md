# #35 강화 학습 한번에 끝내기

> 7단계 · AI 응용 분야 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/35-reinforcement-learning/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/rl-lab/](project/rl-lab/) (`uv run main.py train`)

## 이 강의에서 만들 것
강화 학습을 한 편에 담습니다. 에이전트 · 환경 · 보상의 고리, MDP와 Bellman 방정식, 동적 계획법(가치 반복 · 정책 반복), Monte Carlo와 TD, Q-러닝과 SARSA(절벽 걷기), DQN(경험 재생 · 목표 신경망), 정책 경사(REINFORCE · 기준선), Actor-Critic과 PPO(GAE · 자르기), 탐색과 보상 설계(보상 해킹 · 잠재 기반 보상), RLHF(보상 모델 · KL 벌점 · DPO · 평가자 편향), 모델 기반 · 오프라인 · LLM 추론 강화 학습까지, **개념마다 비유 한 장과 핵심 수식 한 장**, 그림으로 원리를 보고 격자 세계와 카트폴에서 직접 학습시킵니다. 미로 · 절벽과 RLHF의 답변 후보는 실습용으로 만든 가상 데이터이고, 카트폴은 Gymnasium의 표준 환경입니다. 마지막에 rl-lab 프로젝트로 카트폴 조종사를 학습 · 저장 · 평가합니다.

## 학습 목표
1. 강화 학습의 고리(상태 · 행동 · 보상 · 정책)와 지도 학습과의 차이를 설명한다.
2. MDP · 수익 · 가치 함수 · Bellman 방정식을 쓰고, 가치 반복과 정책 반복으로 미로를 푼다.
3. Monte Carlo · TD · SARSA · Q-러닝을 구현하고 절벽 걷기에서 on-policy와 off-policy의 차이를 보인다.
4. DQN · REINFORCE · PPO로 카트폴을 학습시키고 학습 곡선을 비교한다.
5. 탐색 · 보상 설계 · 보상 해킹을 설명하고 잠재 기반 보상으로 고친다.
6. RLHF의 보상 모델 · KL 벌점 · DPO를 장난감 예제로 구현하고 평가자 편향의 영향을 설명한다.

## 선수 지식
#20 확률과 통계(기댓값), #27 딥러닝 · PyTorch, #28 자연어처리(LLM), #32 추천 시스템(밴딧).

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 스스로 배우는 에이전트 | |
| 강화 학습이란 | |
| MDP와 Bellman 방정식 | |
| 동적 계획법 | |
| Monte Carlo와 TD | |
| Q-러닝과 SARSA | |
| DQN | |
| 정책 경사 | |
| Actor-Critic과 PPO | |
| 탐색과 보상 설계 | |
| RLHF: 사람의 선호로 배우기 | |
| 강화 학습의 지도 | |
| 실습: 카트폴 조종사 | |
| 정리 | |
