"""수집기가 연습 서점에서 의도대로 동작하는지 확인합니다 (내 컴퓨터 안에서만 요청)."""
import pandas as pd
import pytest

from practice_site import data
from scraper import (Disallowed, PoliteSession, crawl_list, fetch_api, monitor, next_page, parse_detail,
                     parse_list, to_int)


def test_to_int():
    assert to_int("18,000원") == 18000
    assert to_int("₩ 1,234") == 1234
    assert to_int("") == 0


def test_parse_list_and_next(site):
    sess = PoliteSession(site.url, delay=0)
    r = sess.get("/books")
    rows = parse_list(r.text, r.url)
    assert len(rows) == data.PER_PAGE
    first = rows[0]
    assert first["id"] == 1 and first["price"] == data.BOOKS[0]["base_price"]
    assert first["url"].endswith("/books/1") and 1 <= first["rating"] <= 5
    assert next_page(r.text, r.url).endswith("page=2")
    last = sess.get("/books?page=4")
    assert next_page(last.text, last.url) is None


def test_crawl_list_gets_every_book_once(site):
    df = crawl_list(PoliteSession(site.url, delay=0))
    assert len(df) == data.N_BOOKS and df.id.is_unique
    assert df.page.max() == 4


def test_detail_table(site):
    d = parse_detail(PoliteSession(site.url, delay=0).get("/books/7").text)
    b = data.BOOKS[6]
    assert d["isbn"] == b["isbn"] and d["pages"] == b["pages"] and d["publisher"] == b["publisher"]


def test_html_and_api_agree(site):
    sess = PoliteSession(site.url, delay=0)
    html = crawl_list(sess)[["id", "price"]]
    api = fetch_api(sess, size=20)[["id", "price"]]
    assert html.sort_values("id").reset_index(drop=True).equals(api.sort_values("id").reset_index(drop=True))


def test_robots_blocks_admin(site):
    sess = PoliteSession(site.url, delay=0)
    assert sess.delay == 1                      # Crawl-delay: 1 을 따름
    with pytest.raises(Disallowed):
        sess.get("/admin/")


def test_retry_after_429_and_503(site):
    sess = PoliteSession(site.url, delay=0, cache=False, respect_robots=False)
    codes = [sess.get("/limited").status_code for _ in range(4)]
    assert codes == [200] * 4                   # 429를 받으면 Retry-After만큼 기다렸다 다시
    assert any(s == 429 for _, _, s, _ in sess.log)
    assert sess.get("/flaky").status_code == 200
    assert [s for _, p, s, _ in sess.log if p == "/flaky"] == [503, 503, 200]


def test_cache_sends_once(site):
    sess = PoliteSession(site.url, delay=0)
    sess.get("/books"); sess.get("/books")
    assert sum(p == "/books" for _, p, _, _ in sess.log) == 1


def test_monitor_finds_changes(tmp_path, site):
    sess = PoliteSession(site.url, delay=0, cache=False)
    day0 = fetch_api(sess, size=50)
    site.day = 1
    day1 = fetch_api(sess, size=50)
    monitor.save(tmp_path / "p.db", 0, day0)
    monitor.save(tmp_path / "p.db", 1, day1)
    assert len(monitor.load(tmp_path / "p.db")) == 2 * data.N_BOOKS
    ch = monitor.changes(day0, day1)
    assert len(ch) > 0 and set(ch["변화"]) <= {"할인", "인상", "품절", "다시 입고", "할인 품절", "인상 품절",
                                               "할인 다시 입고", "인상 다시 입고"}
    sale = ch[ch["변화"].str.startswith("할인")]
    assert (sale["차이"] < 0).all()
    assert isinstance(ch, pd.DataFrame)
