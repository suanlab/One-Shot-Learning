# #22 pandas 한번에 끝내기

> 4단계 · AI 수학·데이터 과학 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/22-pandas/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/cafe-report/](project/cafe-report/) (`uv run main.py report`)

## 이 강의에서 만들 것
가상의 카페 체인 6개월 주문 기록 12,060건으로 만드는 「카페 매출 리포트」. 중복 · 표기 흔들림 · 이상값을 정제하고, 가게 · 메뉴 표를 합치고, 가게별 · 시간대별 · 월별로 묶어 리포트를 만듭니다. 선택 · groupby · merge · pivot을 그림과 애니메이션으로 봅니다.

## 학습 목표
1. Series와 DataFrame의 구조(값 · 인덱스 · 열)를 설명하고, CSV를 자료형에 맞게 읽어 훑어본다.
2. loc · iloc · 불리언 조건 · query로 원하는 행과 열을 고른다.
3. 결측치 · 중복 · 표기 흔들림 · 이상값을 찾아 정제한다.
4. 새 열을 만들고, groupby · agg · pivot_table로 「가게별 · 월별」 질문에 답한다.
5. merge · concat으로 표를 합치고, melt · pivot으로 모양을 바꾼다.
6. 날짜를 다루고 resample · rolling으로 시계열을 요약한다.

## 선수 지식
#21 NumPy(배열 · 브로드캐스팅 · 불리언 마스크), #20 확률과 통계(평균 · 분포).

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 엑셀을 코드로 | |
| Series와 DataFrame | |
| 읽고 훑어보기 | |
| 선택과 필터링 | |
| 결측치와 정제 | |
| 새 열 만들기 | |
| 그룹과 집계 | |
| 합치기 | |
| 모양 바꾸기 | |
| 시계열 | |
| 실습: 카페 매출 리포트 | |
| 정리 | |
