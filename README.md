# 한번에 끝내기 · One-Shot Learning 2027

**[이수안컴퓨터연구소](https://www.youtube.com/@suanlab) · [SuanLab](https://suanlab.com)**의 2027년 강의 시리즈 「한번에 끝내기」의 공식 실습 저장소입니다.
모든 편은 「~ 한번에 끝내기」라는 이름으로, 주제 하나를 나누지 않고 한 영상에서 끝냅니다.
컴퓨터 기초부터 최신 AI 연구까지 9단계 54편을 매주 한 편씩 공개합니다.

- YouTube: [이수안컴퓨터연구소](https://www.youtube.com/@suanlab)
- 홈페이지: [suanlab.com](https://suanlab.com)

## 실습 환경

모든 노트북은 **Google Colab**과 **로컬(uv)** 환경에서 똑같이 실행됩니다.

**Colab**: 각 편 README의 「Colab에서 열기」 버튼을 누르세요.

**로컬**
```bash
# uv 설치: https://docs.astral.sh/uv/
git clone https://github.com/suanlab/One-Shot-Learning.git
cd One-Shot-Learning
uv sync                      # 공통 패키지 설치
uv sync --group dl           # 단계별 추가 패키지 (data, ml, dl, llm)
uv run jupyter lab
```

**제작용 도구** (영상 만들기에는 [ffmpeg](https://ffmpeg.org)가 필요합니다)
```bash
uv sync --group dev && uv run playwright install chromium
uv run scripts/new_episode.py 02 dev-env "개발 환경 한번에 끝내기" --stage 1 --chapters "터미널, 파이썬 설치, VS Code"
uv run scripts/colab_format.py episodes templates examples      # Colab 표시 규칙 정리
uv run scripts/render_review.py episodes/01-computer-intro/notebook.ipynb   # 검토본 만들기
uv run pytest tests                                              # suanviz 검사
uv run scripts/record_visual.py episodes/01-computer-intro/notebook.ipynb --cell "질문 하나의 여정" --shorts --hook "ChatGPT에 질문하면"
uv run scripts/make_slides.py episodes/01-computer-intro --pdf   # HTML 슬라이드 덱 (+ 인쇄용 PDF), 로컬에 script.md가 있으면 S 발표자 모드에 넣음
uv run scripts/make_voice.py 1                                   # 로컬 script.md를 슬라이드별 음성(wav)으로 (SuanVoice, SUANVOICE_KEY 필요)
uv run scripts/record_lecture.py --deck deck.html --script script.md --voice 음성 --cues cues.json --out out --join lecture.mp4   # 덱을 넘기며 강의하는 영상
uv run scripts/make_thumbnail.py 01 "컴퓨터 개론 한번에 끝내기" --hook "0과 1에서 ChatGPT까지"
uv run scripts/youtube_meta.py episodes/01-computer-intro --times times.txt
```

## 커리큘럼

| 단계 | 편 | 공개 기간 |
| --- | --- | --- |
| 1. 컴퓨터·프로그래밍 기초 | #01 ~ #05 | 2027년 1월 ~ 2월 |
| 2. 컴퓨터 과학 핵심 | #06 ~ #12 | 2월 ~ 3월 |
| 3. 웹·DB·클라우드·데이터 엔지니어링 | #13 ~ #17 | 3월 말 ~ 4월 |
| 4. AI 수학·데이터 과학 | #18 ~ #25 | 5월 ~ 6월 |
| 5. 머신러닝 | #26 | 6월 |
| 6. 딥러닝 | #27 | 6월 ~ 7월 |
| 7. AI 응용 분야 | #28 ~ #37 | 7월 ~ 9월 |
| 8. LLM과 에이전트 | #38 ~ #44 | 10월 ~ 11월 |
| 9. 최신 연구 | #45 ~ #54 | 11월 ~ 2028년 1월 |

### 편 목록

| 단계 | 편 | 제목 |
| --- | --- | --- |
| 1. 컴퓨터·프로그래밍 기초 | #01 | [컴퓨터 개론 한번에 끝내기](episodes/01-computer-intro/) |
|  | #02 | [개발 환경 한번에 끝내기](episodes/02-dev-environment/) |
|  | #03 | [파이썬 한번에 끝내기](episodes/03-python/) |
|  | #04 | [Git·GitHub 한번에 끝내기](episodes/04-git-github/) |
|  | #05 | [파이썬 게임 만들기 한번에 끝내기](episodes/05-python-game/) |
| 2. 컴퓨터 과학 핵심 | #06 | [C 언어 한번에 끝내기](episodes/06-c-language/) |
|  | #07 | [자료구조 한번에 끝내기](episodes/07-data-structures/) |
|  | #08 | [알고리즘 한번에 끝내기](episodes/08-algorithms/) |
|  | #09 | [운영체제 한번에 끝내기](episodes/09-operating-systems/) |
|  | #10 | [컴퓨터 구조 한번에 끝내기](episodes/10-computer-architecture/) |
|  | #11 | [네트워크 한번에 끝내기](episodes/11-networks/) |
|  | #12 | [데이터베이스 한번에 끝내기](episodes/12-databases/) |
| 3. 웹·DB·클라우드·데이터 엔지니어링 | #13 | [소프트웨어 공학 한번에 끝내기](episodes/13-software-engineering/) |
|  | #14 | [웹 개발 한번에 끝내기](episodes/14-web-development/) |
|  | #15 | [도커와 클라우드 배포 한번에 끝내기](episodes/15-docker-cloud/) |
|  | #16 | [데이터 엔지니어링 한번에 끝내기](episodes/16-data-engineering/) |
|  | #17 | [정보 보안 한번에 끝내기](episodes/17-security/) |
| 4. AI 수학·데이터 과학 | #18 | [선형대수 한번에 끝내기](episodes/18-linear-algebra/) |
|  | #19 | [미적분 한번에 끝내기](episodes/19-calculus/) |
|  | #20 | [확률과 통계 한번에 끝내기](episodes/20-probability-statistics/) |
|  | #21 | [NumPy 한번에 끝내기](episodes/21-numpy/) |
|  | #22 | [pandas 한번에 끝내기](episodes/22-pandas/) |
|  | #23 | [데이터 시각화 한번에 끝내기](episodes/23-data-visualization/) |
|  | #24 | [웹 데이터 수집 한번에 끝내기](episodes/24-web-scraping/) |
|  | #25 | [데이터 전처리 · EDA 한번에 끝내기](episodes/25-preprocessing-eda/) |
| 5. 머신러닝 | #26 | [머신러닝 한번에 끝내기](episodes/26-machine-learning/) |
| 6. 딥러닝 | #27 | [딥러닝 · PyTorch 한번에 끝내기](episodes/27-deep-learning-pytorch/) |
| 7. AI 응용 분야 | #28 | [자연어처리 한번에 끝내기](episodes/28-natural-language-processing/) |
|  | #29 | [컴퓨터 비전 한번에 끝내기](episodes/29-computer-vision/) |
|  | #30 | [시계열 한번에 끝내기](episodes/30-time-series/) |
|  | #31 | [음성 · 오디오 한번에 끝내기](episodes/31-speech-audio/) |
|  | #32 | [추천 시스템 한번에 끝내기](episodes/32-recommender-systems/) |
|  | #33 | [그래프 신경망 한번에 끝내기](episodes/33-graph-neural-networks/) |
|  | #34 | [생성 모델 한번에 끝내기](episodes/34-generative-models/) |
|  | #35 | [강화 학습 한번에 끝내기](episodes/35-reinforcement-learning/) |
|  | #36 | [멀티모달 한번에 끝내기](episodes/36-multimodal/) |
|  | #37 | [MLOps 한번에 끝내기](episodes/37-mlops/) |
| 8. LLM과 에이전트 | #38 | [LLM 한번에 끝내기](episodes/38-llm/) |
|  | #39 | [프롬프트 엔지니어링 한번에 끝내기](episodes/39-prompting/) |
|  | #40 | [LLM 파인튜닝 한번에 끝내기](episodes/40-finetuning/) |
|  | #41 | [RAG 한번에 끝내기](episodes/41-rag/) |
|  | #42 | [AI 에이전트 한번에 끝내기](episodes/42-agents/) |
|  | #43 | [LLM 서빙 · 최적화 한번에 끝내기](episodes/43-serving/) |
|  | #44 | [LLM 평가와 안전 한번에 끝내기](episodes/44-eval-safety/) |
| 9. 최신 연구 | #45 | [LLM 해석가능성 한번에 끝내기](episodes/45-interpretability/) |
|  | #46 | [자기 지도 학습 · 월드 모델 한번에 끝내기](episodes/46-ssl-world-model/) |
|  | #47 | [테스트 시간 학습 한번에 끝내기](episodes/47-test-time/) |
|  | #48 | [효율적 아키텍처 한번에 끝내기](episodes/48-efficient-arch/) |
|  | #49 | [확산 언어 모델 한번에 끝내기](episodes/49-diffusion-lm/) |
|  | #50 | [추론 모델 한번에 끝내기](episodes/50-reasoning/) |
|  | #51 | [모델 병합 · 지속 학습 한번에 끝내기](episodes/51-merging/) |
|  | #52 | [AI for Science 한번에 끝내기](episodes/52-ai-science/) |
|  | #53 | [로봇 · 체화 AI 한번에 끝내기](episodes/53-robotics/) |
|  | #54 | [AI 연구 방법 한번에 끝내기](episodes/54-research/) |

## 저장소 구조

```
One-Shot-Learning/
├── episodes/
│   ├── 01-computer-intro/
│   │   ├── README.md          편 소개, 학습 목표, 챕터
│   │   ├── notebook.ipynb     강의 노트북
│   │   ├── project/           실습 프로젝트 코드
│   │   ├── data/              실습 데이터 (작은 파일만)
│   │   ├── slides/            HTML 슬라이드 덱 · PDF (생성물)
│   │   └── requirements.txt   이 편의 패키지 (버전 고정)
│   └── ...
├── templates/notebook_template.ipynb
├── suanviz.py                 공용 모션 그래픽 부품 (버전마다 v태그)
├── examples/suanviz_demo.ipynb  suanviz 사용 예
├── scripts/
│   ├── new_episode.py         새 편 폴더 만들기 (--chapters로 챕터까지)
│   ├── colab_format.py        Colab 표시 규칙 정리·검사
│   ├── render_review.py       실행 결과가 담긴 검토본 HTML 만들기
│   ├── record_visual.py       노트북 그림을 영상(mp4·gif)·PNG로 (쇼츠·슬라이드)
│   ├── make_slides.py         노트북으로 HTML 슬라이드 덱(그림이 살아 움직임) · PDF
│   ├── make_voice.py          녹화 스크립트를 슬라이드별 음성으로 (SuanVoice). 읽는 규칙 voice_rules.json · 읽는 사전 voice_dict.json
│   ├── record_lecture.py      덱 + 음성 + 동작표로 강의 영상(mp4): 스포트라이트 · 드래그 형광펜
│   ├── make_thumbnail.py      유튜브 썸네일·쇼츠 표지
│   └── youtube_meta.py        설명란 초안 (챕터 타임스탬프, 링크, 해시태그)
├── tests/test_suanviz.py      suanviz 부품 검사 (브라우저 포함)
├── docs/
│   ├── STYLE_GUIDE.md         노트북·코드 작성 규칙
│   ├── VISUAL_GUIDE.md        용도별 시각화 도구 선택
│   └── EPISODE_CHECKLIST.md   편당 제작 체크리스트
└── pyproject.toml
```

## 라이선스

코드와 강의 내용(노트북, 슬라이드, 그림, 영상) 모두 [All Rights Reserved](LICENSE)입니다. 개인 학습 목적의 열람·실행·수정은 허용되며, 재배포, 다른 소프트웨어·서비스에 포함, 교육·상업적 이용은 사전 허락이 필요합니다.

ⓒ 2027 [SuanLab](https://suanlab.com) · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab)
