# #24 웹 데이터 수집 한번에 끝내기

> 4단계 · AI 수학·데이터 과학 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/24-web-scraping/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/scrape-lab/](project/scrape-lab/) (`uv run main.py monitor`)

## 이 강의에서 만들 것
연습 서점 「수안책방」(내 컴퓨터 안에서만 도는 웹 사이트, 책 48권은 모두 지어낸 것)의 책을 HTML · API · 브라우저로 모아 표로 만들고, robots.txt · 간격 · 재시도 · 캐시를 지키는 예의 바른 수집기와 날마다 책값 변화를 알려 주는 모니터를 만듭니다. 실습 요청은 모두 연습 서점으로만 갑니다.

## 학습 목표
1. 데이터를 얻는 길(파일 · API · HTML · 브라우저) 중 알맞은 것을 고른다.
2. requests로 요청을 보내고 상태 코드 · 헤더 · 인코딩을 다룬다.
3. HTML 구조를 읽고 CSS 선택자와 BeautifulSoup으로 값을 꺼내 표로 만든다.
4. 여러 페이지와 JSON API를 따라가며 빠짐없이 모은다.
5. robots.txt · 간격 · 재시도 · 캐시로 서버에 부담을 주지 않고, 법과 약관을 확인한다.
6. 로그인 세션과 자바스크립트로 그리는 페이지를 다룬다.

## 선수 지식
#22 pandas(DataFrame), #14 웹 개발(HTML · HTTP), #03 파이썬.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 웹 페이지가 표가 되기까지 | |
| 웹 데이터 수집이란 | |
| HTTP 요청과 응답 | |
| HTML 구조와 선택자 | |
| 목록과 표 긁어 오기 | |
| 여러 페이지 돌기 | |
| API로 받기 | |
| 예의 바른 수집 | |
| 로그인과 세션 | |
| 자바스크립트로 그리는 페이지 | |
| 실습: 책값 모니터 | |
| 정리 | |
