# #28 자연어처리 한번에 끝내기

> 7단계 · AI 응용 분야 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/28-natural-language-processing/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/nlp-lab/](project/nlp-lab/) (`uv run main.py compare`)

## 이 강의에서 만들 것
자연어처리를 한 편에 담습니다. 정규화와 토큰화(글자 · 어절 · 형태소 · BPE), 어휘 사전과 패딩, Bag of Words · TF-IDF · n-gram, n-gram 언어 모델과 퍼플렉서티, Word2Vec(skip-gram · 네거티브 샘플링), RNN · BPTT · 기울기 소실, LSTM · GRU, seq2seq와 디코딩 전략, 어텐션, 트랜스포머(셀프 어텐션 · multi-head · 위치 인코딩 · 마스크), 사전 학습 언어 모델(BERT · GPT · T5), NLP 태스크와 평가(개체명 · BLEU · ROUGE · 오류 분석)까지, **개념마다 비유 한 장과 핵심 수식 한 장**, 그림과 애니메이션으로 원리를 보고 PyTorch로 직접 구현해 돌려 봅니다. 데이터는 「단어만 세면 틀리고 순서를 봐야 맞히는」 가상 영화 리뷰(실제 리뷰 아님)와 숫자 → 한글 읽기 쌍입니다. 마지막에 nlp-lab 프로젝트로 TF-IDF · GRU · 트랜스포머를 같은 평가 데이터로 비교하고, 감성 분류기를 저장해 새 문장을 판정하며, 글자 단위 미니 GPT로 리뷰를 써 봅니다. Colab에서는 네이버 영화 리뷰(NSMC)와 한국어 BERT · GPT-2로 바꿔 볼 수 있습니다.

## 학습 목표
1. 글을 정규화하고 토큰화(공백 · 글자 · BPE)해 번호 텐서로 바꾼다.
2. Bag of Words · TF-IDF와 n-gram 언어 모델의 원리와 한계를 설명한다.
3. Word2Vec으로 단어 임베딩을 학습하고 비슷한 단어를 찾는다.
4. RNN · LSTM · GRU가 순서를 읽는 원리와 기울기 소실 문제를 설명한다.
5. seq2seq와 어텐션, 트랜스포머의 셀프 어텐션을 수식과 코드로 구현한다.
6. BERT · GPT의 사전 학습 방식을 비교하고, 미니 GPT로 글을 생성한다.
7. 분류 · 시퀀스 레이블링 · 생성 태스크를 알맞은 지표로 평가한다.

## 선수 지식
#27 딥러닝 · PyTorch, #26 머신러닝, #18 선형대수(가볍게).

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 글을 읽는 신경망 | |
| 자연어처리란 | |
| 텍스트 전처리와 토큰화 | |
| Bag of Words와 TF-IDF | |
| 언어 모델 | |
| 단어 임베딩 | |
| 순환 신경망 | |
| LSTM과 GRU | |
| seq2seq | |
| 어텐션 | |
| 트랜스포머 | |
| 사전 학습 언어 모델 | |
| NLP 태스크와 평가 | |
| 실습: 리뷰 감성 분석과 미니 GPT | |
| 정리 | |
