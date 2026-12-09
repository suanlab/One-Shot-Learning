"""scrape-lab: 연습 서점 「수안책방」을 띄우고, 예의 바르게 모으고, 책값 변화를 감시합니다.

    uv run main.py serve              연습 서점을 http://127.0.0.1:8024 에 띄우기 (Ctrl+C로 끄기)
    uv run main.py crawl              목록 4쪽 + 상세 48쪽을 모아 out/books.csv
    uv run main.py api                같은 책을 JSON API로 모아 out/books_api.csv
    uv run main.py monitor --days 3   하루씩 지나며 값 · 재고를 out/prices.db에 쌓고 바뀐 책 알려 주기

serve 말고는 연습 서점을 백그라운드로 직접 띄우므로 따로 켜 둘 필요가 없습니다.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from practice_site import start
from scraper import PoliteSession, crawl_details, crawl_list, fetch_api, monitor

OUT = Path(__file__).resolve().parent / "out"


def cmd_serve(port: int = 8024):
    site = start(port=port)
    print(f"수안책방: {site.url}  (robots.txt · /books · /api/books · /login …)  Ctrl+C로 끄기")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        site.stop()


def cmd_crawl(delay: float = 0.2, out: Path = OUT) -> pd.DataFrame:
    site = start()
    try:
        sess = PoliteSession(site.url, delay=delay)
        books = crawl_list(sess)
        detail = crawl_details(sess, books.url)
        df = books.merge(detail[["url", "isbn", "publisher", "category", "pages", "published"]], on="url")
    finally:
        site.stop()
    out.mkdir(exist_ok=True)
    df.to_csv(out / "books.csv", index=False, encoding="utf-8-sig")
    took = sess.log[-1][0] - sess.log[0][0]
    print(f"요청 {len(sess.log)}번 · {took:.1f}초 · 책 {len(df)}권 → {out / 'books.csv'}")
    return df


def cmd_api(out: Path = OUT) -> pd.DataFrame:
    site = start()
    try:
        sess = PoliteSession(site.url, delay=0.1)
        df = fetch_api(sess, size=20)
    finally:
        site.stop()
    out.mkdir(exist_ok=True)
    df.to_csv(out / "books_api.csv", index=False, encoding="utf-8-sig")
    print(f"요청 {len(sess.log)}번 · 책 {len(df)}권 → {out / 'books_api.csv'}")
    return df


def cmd_monitor(days: int = 3, out: Path = OUT) -> list[pd.DataFrame]:
    out.mkdir(exist_ok=True)
    db = out / "prices.db"
    db.unlink(missing_ok=True)
    site = start()
    found = []
    try:
        sess = PoliteSession(site.url, delay=0.05, cache=False)
        prev = None
        for day in range(days):
            site.day = day
            today = fetch_api(sess, size=50)
            monitor.save(db, day, today)
            if prev is not None:
                ch = monitor.changes(prev, today)
                found.append(ch)
                print(f"\n{day}일째: 바뀐 책 {len(ch)}권")
                print(ch.to_string(index=False) if len(ch) else "  (없음)")
            prev = today
    finally:
        site.stop()
    print(f"\n저장: {db} ({len(monitor.load(db))}줄)")
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve").add_argument("--port", type=int, default=8024)
    sub.add_parser("crawl").add_argument("--delay", type=float, default=0.2)
    sub.add_parser("api")
    sub.add_parser("monitor").add_argument("--days", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        cmd_serve(a.port)
    elif a.cmd == "crawl":
        cmd_crawl(a.delay)
    elif a.cmd == "api":
        cmd_api()
    else:
        cmd_monitor(a.days)


if __name__ == "__main__":
    sys.exit(main())
