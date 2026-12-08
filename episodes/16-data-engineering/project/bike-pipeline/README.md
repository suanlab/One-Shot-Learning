# bike-pipeline: 공공자전거 데이터 파이프라인

「#16 데이터 엔지니어링 한번에 끝내기」의 실습 프로젝트입니다. 공공 API에서 대여 기록을 모아 정제 · 검사하고, Parquet 레이크와 DuckDB 웨어하우스에 쌓습니다.

| 파일 | 하는 일 |
| --- | --- |
| `bikepipe/source.py` | 연습용 공공자전거 API (날짜 · 페이지별 JSON, 지저분한 데이터, 가끔 503) |
| `bikepipe/extract.py` | 수집: 페이지 넘기기 · 지수 백오프 재시도 · `raw/`에 원본 그대로 저장 |
| `bikepipe/clean.py` | 정제 규칙(시각 · 거리 · 공백 · 중복 · 이상값)과 적재 전 품질 검사 |
| `bikepipe/store.py` | `lake/rentals/date=…/part-0.parquet` 날짜 파티션, 통째로 바꿔치기(멱등) |
| `bikepipe/warehouse.py` | DuckDB 스타 스키마(fact_rental · dim_station · dim_date)와 보고서 SQL |
| `bikepipe/dag.py` | 작은 오케스트레이터: 의존 순서 · 재시도 · 실패하면 아래 작업 건너뛰기 |
| `main.py` | `run` · `backfill` · `report` 명령 |
| `tests/test_pipeline.py` | 테스트 16개 (재시도 · 정제 · 품질 · 멱등 · 끝에서 끝까지 · DAG) |
| `Dockerfile` · `daily.yml` | 컨테이너, 매일 새벽 자동 실행(GitHub Actions) |

## 실행
```bash
uv sync --group dev
uv run pytest                                               # 테스트 16개
uv run main.py run --date 2027-04-01                        # 하루치
uv run main.py backfill --start 2027-04-01 --end 2027-04-28 # 한 달치 한꺼번에
uv run main.py report                                       # 날짜별 대여 · 붐비는 대여소
```
`--api`를 주지 않으면 연습용 API를 내 컴퓨터에 띄워서 씁니다. 결과는 `data/`(raw · lake · warehouse.duckdb)에 쌓이고, 저장소에는 올리지 않습니다. 저장 위치는 `BIKE_ROOT` 환경 변수로 바꿉니다.

## 도커로
```bash
docker build -t bike-pipeline .
docker run --rm -v bike-data:/data bike-pipeline backfill --start 2027-04-01 --end 2027-04-07
docker run --rm -v bike-data:/data bike-pipeline report
```

## 진짜 공공데이터로
공공데이터포털에서 인증키를 받아 저장소 Secrets(`BIKE_API_URL`)에 넣고, `extract.py`의 요청 주소와 `clean.py`의 필드 이름을 실제 API에 맞추면 같은 파이프라인이 그대로 돕니다. `daily.yml`을 `.github/workflows/`로 옮기면 매일 새벽 3시 30분에 어제치를 받습니다.
