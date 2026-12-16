# #31 음성 · 오디오 한번에 끝내기

> 7단계 · AI 응용 분야 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/31-speech-audio/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/audio-lab/](project/audio-lab/) (`uv run main.py train`)

## 이 강의에서 만들 것
음성 · 오디오를 한 편에 담습니다. 소리의 물리(진동수 · 진폭 · 배음 · 데시벨), 디지털 오디오(표본화 · Nyquist · 앨리어싱 · 양자화 · WAV), 푸리에 변환(FFT · 스펙트럼), spectrogram(STFT · 창 길이 트레이드오프), Mel spectrogram과 MFCC, 오디오 신호 처리(필터 · 스펙트럼 게이팅 잡음 제거 · 리샘플링 · 증강 · SpecAugment), 소리 분류(로그 Mel CNN vs MFCC + 로지스틱), 음성의 구조(원천-필터 모델 · formant · 음높이), 음성 인식(CTC · 그리디 디코딩 · 글자 오류율), 사전 학습 음성 모델(wav2vec 2.0 · HuBERT · Whisper), 음성 합성(음향 모델 + 보코더 · Griffin-Lim · 작은 TTS), 오디오 생성과 신경 코덱(잔차 벡터 양자화 · 오디오 언어 모델)까지, **개념마다 비유 한 장과 핵심 수식 한 장**, 그림 · 애니메이션 · 직접 들어 보는 소리로 원리를 익힙니다. 데이터는 실습용으로 만든 가상 소리 6종류(휘파람 · 사이렌 · 북 · 박수 · 화음 · 새소리)와 원천-필터 모델로 만든 가상 모음 음성이며 실제 녹음이 아닙니다. 마지막에 audio-lab 프로젝트로 소리 분류기 · 모음 받아쓰기 · 모음 말하기를 학습하고 WAV 파일로 주고받습니다. Colab에서는 Whisper로 진짜 영어 음성을 받아써 볼 수 있습니다.

## 학습 목표
1. 소리를 진동수 · 진폭 · 배음으로 설명하고, 표본화 · 양자화 · Nyquist 주파수를 계산한다.
2. 푸리에 변환과 STFT로 소리를 주파수와 시간으로 펼치고, Mel spectrogram과 MFCC를 만든다.
3. 필터 · 잡음 제거 · 증강 같은 오디오 처리를 하고, 로그 Mel CNN으로 소리를 분류한다.
4. 원천-필터 모델로 모음을 만들고, formant와 음높이를 측정한다.
5. CTC로 음성 인식기를 학습하고 글자 오류율로 평가하며, Whisper 같은 사전 학습 모델을 설명한다.
6. Mel → 파형 합성(Griffin-Lim)과 작은 TTS, 신경 오디오 코덱의 원리를 설명하고 직접 돌려 본다.

## 선수 지식
#19 미적분(삼각함수), #27 딥러닝 · PyTorch, #28 자연어처리(RNN · 트랜스포머), #29 컴퓨터 비전(CNN), #30 시계열.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 소리를 듣는 신경망 | |
| 소리란 | |
| 디지털 오디오 | |
| 푸리에 변환과 주파수 | |
| spectrogram | |
| Mel spectrogram과 MFCC | |
| 오디오 신호 처리 | |
| 소리 분류 | |
| 음성의 구조 | |
| 음성 인식과 CTC | |
| 사전 학습 음성 모델 | |
| 음성 합성 | |
| 오디오 생성과 코덱 | |
| 실습: 소리 분류와 모음 받아쓰기 | |
| 정리 | |
