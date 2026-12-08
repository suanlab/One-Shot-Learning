# study-notes: 스터디 노트 (배포 버전)

「#15 도커와 클라우드 배포 한번에 끝내기」의 실습 프로젝트입니다. #14의 스터디 노트 웹 서비스에 설정 · 헬스 체크 · 로그 · 컨테이너 · 자동 배포를 더했습니다.

| 파일 | 하는 일 |
| --- | --- |
| `app.py` | FastAPI 서버. `NOTES_DB` · `HOST` · `PORT` · `APP_VERSION` 환경 변수, `/healthz`, 한 줄짜리 JSON 접근 로그 |
| `static/` | 화면 (HTML · CSS · 자바스크립트, #14와 같음) |
| `Dockerfile` | python:3.13-slim 바탕, 의존성 먼저 설치(캐시), 일반 사용자 `app`, HEALTHCHECK |
| `.dockerignore` | `.venv` · 테스트 · `*.db` · `.env`를 이미지에서 뺌 |
| `compose.yaml` | 포트 8000, `notes-data` 볼륨(`/data`), 자동 재시작 |
| `deploy.yml` | GitHub Actions: 테스트 → 이미지 빌드 → ghcr.io 푸시 → 배포 |
| `tests/test_app.py` | 테스트 16개 (#14의 13개 + 헬스 체크 · 환경 변수 · 로그) |

## 내 컴퓨터에서 바로 실행
```bash
uv sync --group dev
uv run pytest           # 테스트 16개
uv run app.py           # http://127.0.0.1:8000
```

## 도커로 실행
```bash
docker compose up --build -d          # 이미지 빌드 + 볼륨 + 컨테이너
curl localhost:8000/healthz           # {"status":"ok","version":"1.1.0","notes":0}
docker compose logs -f web            # JSON 로그
docker compose down                   # 컨테이너를 지워도 볼륨의 노트는 남음
```

## 설정 (환경 변수)
| 이름 | 기본값 | 뜻 |
| --- | --- | --- |
| `NOTES_DB` | `notes.db` (컨테이너: `/data/notes.db`) | SQLite 파일 위치 |
| `HOST` | `127.0.0.1` (컨테이너: `0.0.0.0`) | 연결을 받을 주소 |
| `PORT` | `8000` | 포트 |
| `APP_VERSION` | `1.1.0` | `/healthz`에 보이는 버전 |

## 자동 배포
`deploy.yml`을 저장소의 `.github/workflows/`로 옮기면 main에 push할 때마다 테스트 후 이미지를 `ghcr.io`에 올립니다. 마지막 배포 단계는 쓰는 플랫폼의 배포 훅 주소를 저장소 Secrets의 `DEPLOY_HOOK_URL`에 넣으면 동작합니다. 비밀은 파일에 적지 않습니다.
