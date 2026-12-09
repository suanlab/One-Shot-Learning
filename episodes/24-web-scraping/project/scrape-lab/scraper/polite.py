"""예의 바른 요청: robots.txt 지키기 · 간격 두기 · 다시 시도 · 캐시 · 내 이름 밝히기."""
import time
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests

USER_AGENT = "scrape-lab/2027 (+https://github.com/suanlab/One-Shot-Learning; practice crawler)"
RETRY_STATUS = {429, 500, 502, 503, 504}


class Disallowed(Exception):
    """robots.txt가 막은 주소를 요청하려 할 때."""


class PoliteSession:
    """requests.Session에 수집 예절을 더한 것.

    - 요청마다 `delay`초 이상 간격을 둡니다 (robots.txt의 Crawl-delay가 더 길면 그것을 따름).
    - robots.txt가 막은 주소는 요청하지 않고 Disallowed를 일으킵니다.
    - 429 · 5xx는 Retry-After 또는 backoff × 2^n초 기다렸다가 다시 시도합니다.
    - 같은 주소는 한 번만 받습니다 (cache=True).
    - 모든 요청을 self.log에 (시각, 주소, 상태, 걸린 초) 로 남깁니다.
    """

    def __init__(self, base: str, *, user_agent: str = USER_AGENT, delay: float = 0.5, retries: int = 3,
                 backoff: float = 0.5, timeout: float = 5, cache: bool = True, respect_robots: bool = True):
        self.base = base.rstrip("/") + "/"
        self.s = requests.Session()
        self.s.headers["User-Agent"] = user_agent
        self.delay, self.retries, self.backoff, self.timeout = delay, retries, backoff, timeout
        self.cache = {} if cache else None
        self.log: list[tuple[float, str, int, float]] = []
        self._last = 0.0
        self.robots = None
        if respect_robots:
            self.robots = RobotFileParser()
            r = self.s.get(urljoin(self.base, "/robots.txt"), timeout=timeout)
            self.robots.parse(r.text.splitlines() if r.ok else [])
            cd = self.robots.crawl_delay(user_agent)
            if cd:
                self.delay = max(self.delay, float(cd))

    def allowed(self, url: str) -> bool:
        return self.robots is None or self.robots.can_fetch(self.s.headers["User-Agent"], url)

    def _wait(self):
        gap = time.monotonic() - self._last
        if gap < self.delay:
            time.sleep(self.delay - gap)
        self._last = time.monotonic()

    def get(self, url: str, **kw) -> requests.Response:
        url = urljoin(self.base, url)
        if kw.get("params"):
            url = requests.Request("GET", url, params=kw.pop("params")).prepare().url
        if not self.allowed(url):
            raise Disallowed(url)
        if self.cache is not None and url in self.cache:
            return self.cache[url]
        for attempt in range(self.retries + 1):
            self._wait()
            t0 = time.monotonic()
            r = self.s.get(url, timeout=self.timeout, **kw)
            self.log.append((time.time(), urlparse(url).path + (("?" + urlparse(url).query) if urlparse(url).query else ""),
                             r.status_code, time.monotonic() - t0))
            if r.status_code not in RETRY_STATUS or attempt == self.retries:
                break
            wait = r.headers.get("Retry-After")
            time.sleep(float(wait) if wait and wait.isdigit() else self.backoff * 2 ** attempt)
        if self.cache is not None and r.ok:
            self.cache[url] = r
        return r
