# scrape-lab · 웹 데이터 수집 실습

「웹 데이터 수집 한번에 끝내기」(#24)의 실습입니다. 내 컴퓨터 안에서만 도는 연습 서점 「수안책방」을 띄우고, 예의 바른 수집기로 책을 모으고, 날마다 책값 변화를 감시합니다.

```bash
uv sync --group dev
uv run pytest -q                     # 연습 서점을 띄워 수집기를 확인 (9개)
uv run main.py serve                 # http://127.0.0.1:8024 연습 서점 (브라우저로 둘러보기)
uv run main.py crawl                 # 목록 4쪽 + 상세 48쪽 → out/books.csv (Crawl-delay 1초라 50초쯤)
uv run main.py api                   # 같은 책을 JSON API로 → out/books_api.csv
uv run main.py monitor --days 3      # 하루씩 지나며 out/prices.db에 쌓고 바뀐 책 알려 주기
```

자바스크립트 페이지를 진짜 브라우저로 읽어 보려면 `uv sync --group browser` 뒤 `uv run playwright install chromium`.

| 폴더 | 하는 일 |
| --- | --- |
| `practice_site/` | 연습 서점: 목록 · 상세 · 베스트셀러 표 · JSON API · API 키 · robots.txt · 429 · 503 · 느린 페이지 · EUC-KR 페이지 · 로그인(CSRF) · 자바스크립트 목록 |
| `scraper/polite.py` | robots.txt · 간격 · 재시도(Retry-After · 지수 백오프) · 캐시 · 요청 기록 |
| `scraper/parse.py` | 카드 · 다음 링크 · 상세 정보 표 꺼내기 |
| `scraper/collect.py` | 목록 따라가기 · 상세 모으기 · API next 따라가기 |
| `scraper/monitor.py` | SQLite에 날마다 쌓기 · 바뀐 책 찾기 |

연습 서점의 책 · 지은이 · 출판사는 모두 지어낸 것입니다. 같은 코드를 실제 사이트에 쓸 때는 그 사이트의 이용 약관과 robots.txt를 먼저 확인하고, 공식 API가 있으면 API를 쓰세요.
