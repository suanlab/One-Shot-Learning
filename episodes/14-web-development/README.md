# #14 웹 개발 한번에 끝내기

> 3단계 · 웹·DB·클라우드·데이터 엔지니어링 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/14-web-development/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/study-notes/](project/study-notes/) (`uv run app.py`)

## 이 강의에서 만들 것
「스터디 노트」 웹 서비스를 처음부터 끝까지 만듭니다. 브라우저가 페이지를 받아 그리는 과정을 보고, 시맨틱 HTML · 폼 · 접근성, CSS 선택자 · 박스 모델 · 캐스케이드, Flex · Grid · 반응형으로 화면을 만들고, 자바스크립트로 DOM을 바꾸고 이벤트에 반응하며 fetch로 서버와 JSON을 주고받습니다. 백엔드는 FastAPI와 Pydantic으로 만들고 SQLite에 저장하며, CORS와 XSS 같은 보안 문제와 AI가 만든 웹 코드를 검증하는 법도 다룹니다. 슬라이드의 웹 페이지 그림은 진짜로 동작해서, 코드가 실행될 때마다 화면이 바뀌는 모습을 볼 수 있습니다.

## 학습 목표
1. 브라우저가 서버에서 페이지를 받아 화면에 그리기까지의 과정을 설명한다.
2. 의미에 맞는 HTML로 구조를 만들고, CSS로 꾸미고 Flex · Grid로 배치한다.
3. 자바스크립트로 DOM을 바꾸고 이벤트에 반응하며, fetch로 서버와 JSON을 주고받는다.
4. FastAPI로 데이터를 검사하고 저장하는 REST API를 만든다.
5. 프론트엔드와 백엔드를 이어 웹 서비스를 만들고, XSS 같은 흔한 보안 문제를 막는다.
6. AI가 만든 웹 코드를 접근성 · 보안 · 동작 면에서 검증한다.
7. 프론트엔드 프레임워크가 상태 · 컴포넌트 · diff로 화면을 고치는 원리를 설명한다.

## 선수 지식
#03 파이썬, #11 네트워크(HTTP · JSON), #12 데이터베이스(SQL), #13 소프트웨어 공학(pytest). 자바스크립트와 웹 프레임워크는 몰라도 됩니다.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 오늘 만들 웹 서비스 | |
| 웹은 어떻게 동작하나 | |
| HTML: 구조와 의미 | |
| CSS: 꾸미기 | |
| CSS 레이아웃 | |
| 자바스크립트 기초 | |
| DOM과 이벤트 | |
| 비동기와 fetch | |
| 프론트엔드 프레임워크: 상태와 컴포넌트 | 15분 |
| 백엔드 API: FastAPI | |
| 프론트엔드와 백엔드 잇기 | |
| AI와 함께 웹 개발 | |
| 실습: 스터디 노트 웹 서비스 | |
| 정리 | |

## 다음 편
#15 도커와 클라우드 배포 한번에 끝내기
