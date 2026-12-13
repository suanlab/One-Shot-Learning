# mini-web: 소켓으로 만든 웹 서버

「#11 네트워크 한번에 끝내기」의 실습 프로젝트입니다. `http.server`나 `requests` 없이 파이썬 `socket`만으로 HTTP 서버와 클라이언트를 만듭니다. HTTP가 「약속된 형식의 글자」를 TCP 위로 주고받는 것임을 직접 확인합니다.

| 파일 | 하는 일 |
| --- | --- |
| `server.py` | 연결마다 스레드 하나, 요청 줄 · 헤더 · 본문을 직접 읽고 응답을 직접 씀 |
| `client.py` | 요청을 글자 그대로 보내고, 받은 응답을 그대로 보여 줌 |

## 실행
터미널 두 개를 엽니다.
```bash
uv run server.py --port 8000                                   # 1) 서버
uv run client.py http://127.0.0.1:8000/api/time                # 2) 클라이언트
uv run client.py http://127.0.0.1:8000/api/notes --post "새 메모"
uv run client.py http://127.0.0.1:8000/api/stream              # LLM처럼 한 단어씩 (SSE)
```
브라우저로 http://127.0.0.1:8000 을 열어도 됩니다.

| 경로 | 내용 |
| --- | --- |
| `/` | HTML 페이지 |
| `/api/time` | 지금 시각 (JSON) |
| `/api/echo?msg=...` | 보낸 글자를 돌려줌 |
| `/api/notes` | GET 목록 · POST 추가 (JSON 본문 `{"text": ...}`) |
| `/api/stream` | Server-Sent Events로 한 단어씩 |
| `/api/slow?ms=200` | 일부러 늦게 답하기 (오래 걸리는 일 흉내) |

ⓒ 2027 [SuanLab](https://suanlab.com) · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) | All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
