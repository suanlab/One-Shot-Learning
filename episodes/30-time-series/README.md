# #30 시계열 한번에 끝내기

> 7단계 · AI 응용 분야 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/30-time-series/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/timeseries-lab/](project/timeseries-lab/) (`uv run main.py train`)

## 이 강의에서 만들 것
시계열을 한 편에 담습니다. 시계열 데이터 다루기(시간 인덱스 · 리샘플링 · 이동 평균 · 시차 · 차분 · 결측 보간), 추세와 계절성 분해(STL · MSTL), 정상성과 자기상관(ADF · ACF · PACF), 예측 평가(시간 순서 분할 · 롤링 백테스트 · 기준선 · MAE · RMSE · MAPE · MASE), 지수 평활(Holt-Winters), ARIMA · SARIMA(예측 구간 · 잔차 검정), 머신러닝 예측(시차 · 달력 · 기온 특징 + LightGBM, 다단계 전략), 딥러닝 예측(LSTM · TCN · PatchTST · DLinear), 시계열 파운데이션 모델(Chronos · TimesFM · Moirai), 이상 탐지(이동 z-점수 · MAD · 정밀도와 재현율)까지, **개념마다 비유 한 장과 핵심 수식 한 장**, 그림과 애니메이션으로 원리를 보고 직접 돌려 봅니다. 데이터는 실습용으로 만든 가상 시간별 전력 수요 2년치(기온 · 공휴일 · 이상치 포함, 실제 데이터 아님)와 statsmodels에 들어 있는 마우나로아 이산화탄소 · 태양 흑점 데이터입니다. 마지막에 timeseries-lab 프로젝트로 전력 수요 예측기를 학습 · 저장하고, 기준선과 백테스트한 뒤 다음 24시간을 예측합니다. Colab에서는 사전 학습 모델 Chronos-Bolt로 제로샷 예측을 해 볼 수 있습니다.

## 학습 목표
1. pandas로 시간 인덱스 데이터를 리샘플링 · 이동 평균 · 시차 · 보간한다.
2. 시계열을 추세 · 계절성 · 나머지로 분해하고, 정상성과 자기상관을 검사한다.
3. 시간 순서를 지키는 분할과 롤링 백테스트로 예측을 평가하고, 기준선과 비교한다.
4. 지수 평활과 ARIMA · SARIMA로 예측하고 예측 구간을 그린다.
5. 특징 공학 + LightGBM, LSTM · TCN · PatchTST · DLinear로 다음 24시간을 예측한다.
6. 시계열 파운데이션 모델의 아이디어를 설명하고, 이동 z-점수로 이상치를 찾는다.

## 선수 지식
#22 pandas, #20 확률과 통계, #27 딥러닝 · PyTorch, #28 자연어처리(RNN · 트랜스포머), #29 컴퓨터 비전(합성곱).

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 내일을 맞히는 모델 | |
| 시계열이란 | |
| 시계열 데이터 다루기 | |
| 추세와 계절성 분해 | |
| 정상성과 자기상관 | |
| 예측 평가하기 | |
| 지수 평활 | |
| ARIMA | |
| 머신러닝으로 예측 | |
| 순환 신경망으로 예측 | |
| 1차원 합성곱과 TCN | |
| 트랜스포머와 선형 모델 | |
| 시계열 파운데이션 모델 | |
| 이상 탐지 | |
| 실습: 전력 수요 예측 | |
| 정리 | |
