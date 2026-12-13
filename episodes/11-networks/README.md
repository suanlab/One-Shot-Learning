# #11 네트워크 한번에 끝내기

> 2단계 · 컴퓨터 과학 핵심 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/11-networks/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/mini-web/](project/mini-web/) (`uv run server.py` · `uv run client.py`)

## 이 강의에서 만들 것
계층과 캡슐화, IP 주소 · 서브넷 · NAT · 라우팅, DNS 조회, TCP(3단계 악수 · 재전송 · 혼잡 제어)와 UDP, HTTP 요청 · 응답 · 메서드 · 상태 코드, HTTPS(TLS · 인증서 · 해시), REST API와 JSON, URL을 치면 일어나는 일, 지연 시간과 대역폭을 다룹니다. 실습에서는 파이썬 `socket`만으로 웹 서버와 HTTP 클라이언트를 만들고, JSON API와 LLM처럼 한 단어씩 보내는 스트리밍(SSE)까지 구현합니다.

## 학습 목표
1. 네트워크를 계층으로 나눠 설명하고, 데이터가 헤더를 달고 전달되는 과정(캡슐화)을 그린다.
2. IP 주소 · 서브넷 · 포트 · DNS가 각각 무엇을 찾는 데 쓰이는지 설명한다.
3. TCP와 UDP의 차이를 말하고, 소켓으로 직접 통신한다.
4. HTTP 요청과 응답을 읽고 쓰며, HTTPS가 무엇을 지키는지 설명한다.
5. JSON API를 호출하고, LLM API의 요청과 스트리밍 방식을 이해한다.
6. 주소창에 URL을 치면 일어나는 일을 처음부터 끝까지 설명한다.
7. 폴링 · SSE · WebSocket의 차이를 설명하고, 상황에 맞는 실시간 통신 방식을 고른다.

## 선수 지식
#03 파이썬, #09 운영체제(프로세스 · 스레드 · 비동기 입출력), #10 컴퓨터 구조(비트와 바이트). 네트워크 장비나 서버 운영 경험은 몰라도 됩니다.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 메시지가 지구 반대편까지 | |
| 네트워크와 계층 | |
| IP 주소와 라우팅 | |
| DNS | |
| TCP와 UDP | |
| HTTP | |
| HTTPS와 보안 | |
| 웹 API와 JSON | |
| 실시간 통신: 폴링 · SSE · WebSocket | 15분 |
| URL을 치면 일어나는 일 | |
| 네트워크 성능 | |
| 실습: 소켓으로 웹 서버 만들기 | |
| 정리 | |

## 다음 편
#12 데이터베이스 한번에 끝내기
