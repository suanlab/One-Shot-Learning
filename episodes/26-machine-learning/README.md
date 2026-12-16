# #26 머신러닝 한번에 끝내기

> 5단계 · 머신러닝 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/26-machine-learning/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/ml-lab/](project/ml-lab/) (`uv run main.py train`)

## 이 강의에서 만들 것
머신러닝 전체를 한 편에 담습니다. 데이터 나누기 · 일반화부터 선형 · 로지스틱 · softmax · 강건 · 분위수 회귀, 회귀 · 분류 평가, 과적합 · 규제(릿지 · 라쏘 · 엘라스틱넷) · 교차 검증 · 튜닝, KNN · SVM · SVR · Naive Bayes · 판별 분석(LDA · QDA) · 결정 트리 · Random Forest · 엑스트라 트리 · Boosting(AdaBoost · Gradient Boosting · XGBoost · LightGBM · CatBoost) · 투표와 스태킹, 모델 해석 · 불균형 데이터(SMOTE), 군집(K-평균 · GMM · 계층 · DBSCAN · HDBSCAN · 민시프트 · 스펙트럴) · 차원 축소(PCA · 커널 PCA · NMF · t-SNE · UMAP) · 이상 탐지(Isolation Forest · LOF · One-Class SVM · 타원 경계) · 연관 규칙과 추천까지, **모델마다 비유 한 장과 핵심 수식 한 장**, 그림과 애니메이션으로 원리를 보고 scikit-learn으로 바로 돌려 봅니다. 마지막에 #25에서 정리한 중고차 데이터(가상 데이터, 실제 시세 아님)로 모델 9개(XGBoost · LightGBM · CatBoost 포함)를 같은 조건에서 비교하고, 가장 좋은 CatBoost를 튜닝해 평가 데이터로 한 번 평가한 뒤 저장해서 예측하는 ml-lab 프로젝트를 만듭니다.

## 학습 목표
1. 지도 · 비지도 학습과 학습 · 검증 · 평가 데이터의 역할을 설명하고 일반화를 따진다.
2. 선형 · 로지스틱 회귀를 손실과 경사 하강으로 이해하고 scikit-learn으로 학습한다.
3. 회귀(MAE · RMSE · R²)와 분류(정밀도 · 재현율 · F1 · ROC · PR) 지표를 상황에 맞게 고른다.
4. 과적합을 규제 · 교차 검증 · 하이퍼파라미터 탐색으로 다룬다.
5. 모델마다 비유와 핵심 수식으로 원리를 설명하고, KNN · SVM · Bayes 분류기 · 트리 · 앙상블(Boosting · 투표 · 스태킹)의 장단점을 비교한다.
6. 순열 중요도 · 부분 의존 그림으로 모델을 해석하고, 불균형 데이터를 지표 · 가중치 · 임계값으로 다룬다.
7. 군집 · 차원 축소 · 이상 탐지 · 연관 규칙 · 추천으로 정답 없는 데이터의 구조를 찾는다.
8. 비교 → 튜닝 → 최종 평가 → 저장 · 예측의 흐름을 프로젝트로 만든다.
9. 확률 보정을 신뢰도 그림 · ECE로 재고, 플랫 스케일링 · 등위 회귀로 고친다.

## 선수 지식
#25 데이터 전처리 · EDA, #22 pandas, #23 데이터 시각화, #18 선형대수 · #19 미적분 · #20 확률과 통계(가볍게).

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 예에서 배우는 프로그램 | |
| 머신러닝이란 | |
| 데이터 나누기와 일반화 | |
| 선형 회귀와 경사 하강 | |
| 회귀 평가 | |
| 로지스틱 회귀와 분류 | |
| 분류 평가 | |
| 과적합과 규제 | |
| 교차 검증과 튜닝 | |
| KNN | |
| SVM | |
| Naive Bayes | |
| 판별 분석 (LDA · QDA) | |
| 결정 트리 | |
| Bagging과 Random Forest | |
| Boosting | |
| 투표와 스태킹 | |
| 모델 해석 | |
| 확률 보정 | 12분 |
| 불균형 데이터 | |
| 군집 | |
| 차원 축소 | |
| 이상 탐지 | |
| 연관 규칙과 추천 | |
| 실습: 중고차 값 예측 | |
| 정리 | |
