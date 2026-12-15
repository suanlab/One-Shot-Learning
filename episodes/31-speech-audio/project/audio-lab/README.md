# audio-lab · 음성 · 오디오 실습

「음성 · 오디오 한번에 끝내기」(#31)의 실습입니다. 실습용으로 만든 가상 소리 6종류(휘파람 · 사이렌 · 북 · 박수 · 화음 · 새소리)와, 원천-필터 모델로 만든 가상 모음 음성(실제 녹음 아님)으로 세 가지를 합니다: 로그 Mel CNN 소리 분류기, CTC 모음 받아쓰기, 작은 TTS + Griffin-Lim 모음 말하기. NumPy · SciPy · PyTorch만 씁니다.

```bash
uv sync --group dev
uv run pytest -q                           # 특징 모양 · FFT · STFT 복원 · CTC 도구 · CNN 학습 (4개)
uv run main.py sample                      # 소리 6종류 예시 WAV → out/samples/
uv run main.py train                       # 로그 Mel CNN → out/cnn.pt
uv run main.py predict out/samples/0.wav   # WAV 판정 (16 kHz 모노 권장)
uv run main.py asr                         # 모음 받아쓰기(CTC) → 글자 오류율 · out/ctc.pt
uv run main.py say 아이우에오               # 작은 TTS + Griffin-Lim → out/say.wav
```

| 파일 | 하는 일 |
| --- | --- |
| `sounds/data.py` | 가상 소리 6종류(배경 잡음 · 섞인 소리 포함) · 원천-필터 모음 합성 · 가상 음성과 프레임 정답 |
| `audiokit/dsp.py` | STFT · 역STFT · Mel 필터뱅크 · 로그 Mel · MFCC · Mel → 선형 · Griffin-Lim · WAV 읽고 쓰기 |
| `audiokit/models.py` | 로그 Mel CNN 분류기 · CTC 인식기(합성곱 + 양방향 GRU) · TinyTTS · SpecAugment |
| `audiokit/ctc.py` | 토큰 사전(빈칸 포함) · 그리디 디코딩 · 글자 오류율 · CTC 학습 루프 |
| `audiokit/train.py` | AdamW + 코사인 스케줄 + 기울기 자르기 + 조기 종료 (증강 포함) |
| `main.py` | sample · train · predict · asr · say |
| `tests/test_audiokit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 없어도 CPU로 명령마다 1 ~ 2분이면 끝납니다.
