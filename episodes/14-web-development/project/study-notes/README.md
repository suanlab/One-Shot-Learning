# study-notes: 스터디 노트 웹 서비스

「#14 웹 개발 한번에 끝내기」의 실습 프로젝트입니다. HTML · CSS · 자바스크립트로 만든 화면이 FastAPI 서버의 API를 부르고, 서버는 SQLite에 노트를 저장합니다.

| 파일 | 하는 일 |
| --- | --- |
| `static/index.html` | 폼 · 검색 칸 · 목록의 뼈대 (시맨틱 HTML, label) |
| `static/style.css` | 색 변수, Grid 두 칸, 카드 목록, 반응형(@media) |
| `static/app.js` | fetch로 API 부르기, 목록 그리기(textContent), 이벤트 |
| `app.py` | FastAPI 엔드포인트 6개, Pydantic 검사, SQLite 저장 |
| `tests/test_app.py` | 테스트 13개 (검사 · 404 · 검색 · 별표 · SQL 인젝션 · XSS) |

## 실행
```bash
uv sync --group dev     # fastapi · uvicorn · pytest · httpx
uv run pytest           # 테스트 13개
uv run app.py           # http://127.0.0.1:8000 (API 설명서: /docs)
```

## API
| 메서드 | 경로 | 하는 일 |
| --- | --- | --- |
| GET | `/api/notes?q=&tag=` | 목록 · 검색 (별표 먼저, 최신 순) |
| POST | `/api/notes` | 새 노트 `{title, tag, body}` → 201 |
| GET | `/api/notes/{id}` | 하나 보기 (없으면 404) |
| PATCH | `/api/notes/{id}` | 별표 `{starred: true}` |
| DELETE | `/api/notes/{id}` | 지우기 → 204 |
| GET | `/api/stats` | 노트 수 · 태그별 개수 |

노트는 `notes.db`(SQLite)에 저장되고, `.gitignore`로 저장소에는 올리지 않습니다.

## 더 해 보기
노트에 「완료」 체크를 더해 보세요. API(app.py) → 테스트 → 화면(app.js · style.css) 순서로.
