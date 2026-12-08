"""수집(Extract): API에서 받아 원본 그대로 raw/에 내려놓습니다."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def get_json(url: str, retries: int = 4, backoff: float = 0.2, log=print) -> dict:
    """GET 요청. 5xx나 연결 오류면 0.2초 → 0.4초 → 0.8초 … 기다렸다가 다시 시도합니다."""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == retries:
                raise
            reason = f"HTTP {e.code}"
        except urllib.error.URLError as e:
            if attempt == retries:
                raise
            reason = str(e.reason)
        wait = backoff * 2 ** attempt
        log(f"  ↻ {reason} → {wait:.1f}초 뒤 다시 ({attempt + 1}/{retries})")
        time.sleep(wait)
    raise RuntimeError("도달하지 않음")


def fetch_rentals(base: str, day: str, size: int = 1000, log=print) -> list[dict]:
    """하루치 대여 기록을 페이지를 넘기며 모두 받습니다."""
    items, page = [], 1
    while True:
        body = get_json(f"{base}/rentals?date={day}&page={page}&size={size}", log=log)
        items += body["items"]
        if page * size >= body["total"]:
            return items
        page += 1


def land(root: Path, day: str | None, name: str, data) -> Path:
    """원본을 raw/date=YYYY-MM-DD/이름.json에 씁니다. 같은 날을 다시 받으면 덮어씁니다(멱등)."""
    path = Path(root) / "raw" / (f"date={day}" if day else "") / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)                      # 다 쓴 뒤에 한 번에 바꿔치기: 반쯤 쓴 파일이 남지 않음
    return path


def extract_day(base: str, root: Path, day: str, log=print) -> dict:
    rows = fetch_rentals(base, day, log=log)
    land(root, day, "rentals", rows)
    land(root, day, "weather", get_json(f"{base}/weather?date={day}", log=log))
    land(root, None, "stations", get_json(f"{base}/stations", log=log)["items"])
    return dict(day=day, rows=len(rows))
