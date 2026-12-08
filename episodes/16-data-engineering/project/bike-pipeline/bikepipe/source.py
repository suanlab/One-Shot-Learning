"""연습용 「공공자전거 공공 API」.

진짜 공공데이터 API처럼 날짜별 대여 기록을 페이지로 나눠 JSON으로 줍니다.
같은 날짜는 언제 받아도 같은 데이터가 나오고(시드 고정), 진짜 데이터처럼 지저분합니다.
  - 시각 형식이 두 가지 (2027-04-01T08:03:00 / 2027/04/01 08:03)
  - 거리가 숫자 · "1.2km" · "850m"로 섞임
  - 이용권 이름에 공백이 붙어 있음, 같은 기록이 두 번 오기도 함
  - 반납 대여소가 비어 있거나, 반납 시각이 대여 시각보다 앞서는 기록
가끔 503(잠시 후 다시)을 돌려주므로 받는 쪽은 다시 시도해야 합니다.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

DISTRICTS = ["강남구", "마포구", "종로구", "송파구", "영등포구"]
STATIONS = [
    dict(station_id=f"ST-{100 + i}", name=name, district=DISTRICTS[i % 5])
    for i, name in enumerate([
        "역삼역 1번 출구", "합정역 7번 출구", "광화문 광장", "잠실역 8번 출구", "여의도공원 앞",
        "강남역 10번 출구", "망원한강공원", "종각역 4번 출구", "석촌호수 입구", "당산역 3번 출구",
        "선릉역 2번 출구", "홍대입구역 9번 출구", "경복궁역 5번 출구", "올림픽공원역", "여의나루역",
        "삼성역 6번 출구", "상수역 1번 출구", "혜화역 2번 출구", "방이동 먹자골목", "문래역 7번 출구",
    ])
]
POPULAR = [3.0, 2.6, 2.0, 2.8, 1.6, 3.4, 1.8, 1.2, 1.4, 1.0, 2.0, 3.0, 1.0, 1.5, 1.3, 2.2, 1.2, 1.1, 0.8, 1.0]   # 붐비는 대여소가 따로 있음


def _rng(*key) -> random.Random:
    h = hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def weather(day: str) -> dict:
    """그날 날씨: 기온(℃)과 강수량(mm)"""
    d = date.fromisoformat(day)
    r = _rng("weather", day)
    temp = round(4 + 0.25 * (d.timetuple().tm_yday - 60) + r.gauss(0, 3), 1)
    rain = round(r.choice([0, 0, 0, 0, 0.5, 2, 8, 25]) * r.uniform(0.6, 1.4), 1)
    return dict(date=day, temp_c=temp, rain_mm=rain)


def _hour_weights(weekend: bool) -> list[float]:
    if weekend:                                   # 주말: 낮에 고르게
        return [0.2, 0.1, 0.1, 0.1, 0.1, 0.2, 0.4, 0.8, 1.4, 2.2, 3.2, 3.8, 4.0, 4.1, 4.2, 4.2, 4.0, 3.6, 3.0, 2.4, 1.8, 1.2, 0.8, 0.4]
    return [0.2, 0.1, 0.1, 0.1, 0.1, 0.4, 1.6, 4.6, 6.0, 2.6, 1.4, 1.6, 2.0, 1.6, 1.5, 1.7, 2.4, 3.6, 6.2, 4.0, 2.4, 1.6, 1.0, 0.5]


def rentals(day: str) -> list[dict]:
    """그날의 대여 기록 전체 (API가 나눠서 줄 원본)"""
    d = date.fromisoformat(day)
    r = _rng("rentals", day)
    w = weather(day)
    weekend = d.weekday() >= 5
    n = int((2600 if weekend else 3200) * (1 - min(w["rain_mm"], 30) / 40) * r.uniform(0.9, 1.1))
    hours = r.choices(range(24), weights=_hour_weights(weekend), k=n)
    out = []
    for i, h in enumerate(sorted(hours)):
        start = datetime(d.year, d.month, d.day, h, r.randrange(60), r.randrange(60))
        minutes = max(2, int(r.lognormvariate(2.6, 0.6)))
        end = start + timedelta(minutes=minutes, seconds=r.randrange(60))
        a = r.choices(range(len(STATIONS)), weights=POPULAR)[0]
        b = a if r.random() < 0.25 else r.randrange(len(STATIONS))
        meters = int(minutes * r.uniform(120, 230))
        rec = dict(
            rental_id=f"R{d:%Y%m%d}-{i:05d}",
            rent_time=start.isoformat() if r.random() < 0.85 else start.strftime("%Y/%m/%d %H:%M"),
            return_time=end.isoformat(),
            rent_station=STATIONS[a]["station_id"],
            return_station=STATIONS[b]["station_id"],
            distance=r.choice([meters, meters, f"{meters / 1000:.1f}km", f"{meters}m"]),
            user_type=r.choice(["정기권", "정기권", "정기권", "일일권", "일일권 ", " 정기권"]),
        )
        k = r.random()
        if k < 0.01:
            rec["return_station"] = None                                  # 반납 정보 누락
        elif k < 0.015:
            rec["return_time"] = (start - timedelta(minutes=5)).isoformat()  # 시계가 틀린 단말기
        elif k < 0.018:
            rec["distance"] = 987654                                      # 말이 안 되는 거리
        out.append(rec)
        if r.random() < 0.01:
            out.append(dict(rec))                                         # 같은 기록이 두 번
    return out


class _Handler(BaseHTTPRequestHandler):
    server_version = "PublicBikeAPI/1.0"

    def log_message(self, *a):          # 조용히
        pass

    def _send(self, code: int, body: dict):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        srv = self.server
        srv.calls += 1
        if url.path == "/stations":
            return self._send(200, dict(items=STATIONS))
        if url.path == "/weather":
            return self._send(200, weather(q["date"]))
        if url.path == "/rentals":
            day, page, size = q["date"], int(q.get("page", 1)), min(int(q.get("size", 1000)), 1000)
            key = (day, page)
            if srv.flaky and key not in srv.failed and _rng("fail", day, page).random() < srv.flaky:
                srv.failed.add(key)                       # 처음 한 번만 실패, 다시 오면 성공
                return self._send(503, dict(error="잠시 후 다시 시도하세요"))
            rows = rentals(day)
            items = rows[(page - 1) * size: page * size]
            return self._send(200, dict(date=day, page=page, size=size, total=len(rows), items=items))
        return self._send(404, dict(error="없는 주소"))


def serve(port: int = 0, flaky: float = 0.3) -> tuple[ThreadingHTTPServer, str]:
    """API 서버를 뒤에서 켜고 (서버, 주소)를 돌려줍니다. port=0이면 빈 포트를 고릅니다."""
    srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    srv.flaky, srv.failed, srv.calls = flaky, set(), 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
