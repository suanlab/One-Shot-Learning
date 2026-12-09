"""목록 페이지 따라가기 · 상세 페이지 모으기 · API 페이지 넘기기."""
from urllib.parse import urlencode

import pandas as pd

from .parse import next_page, parse_detail, parse_list
from .polite import PoliteSession


def crawl_list(sess: PoliteSession, start: str = "/books", max_pages: int = 50) -> pd.DataFrame:
    """「다음 ›」을 따라 마지막 쪽까지 목록을 모읍니다. 이미 본 쪽은 다시 가지 않습니다."""
    url, seen, rows = sess.base.rstrip("/") + start, set(), []
    while url and url not in seen and len(seen) < max_pages:
        seen.add(url)
        r = sess.get(url)
        r.raise_for_status()
        page_rows = parse_list(r.text, url)
        rows += [{**row, "page": len(seen)} for row in page_rows]
        url = next_page(r.text, url)
    return pd.DataFrame(rows).drop_duplicates("id").reset_index(drop=True)


def crawl_details(sess: PoliteSession, urls) -> pd.DataFrame:
    """상세 페이지를 하나씩 받아 정보 표를 모읍니다."""
    out = []
    for u in urls:
        r = sess.get(u)
        if r.ok:
            out.append({"url": u, **parse_detail(r.text)})
    return pd.DataFrame(out)


def iter_api(sess: PoliteSession, path: str = "/api/books", **params):
    """JSON 응답의 next 주소를 따라가며 items를 하나씩 내 줍니다."""
    url = path + ("?" + urlencode(params) if params else "")
    while url:
        r = sess.get(url)
        r.raise_for_status()
        d = r.json()
        yield from d["items"]
        url = d.get("next")


def fetch_api(sess: PoliteSession, **params) -> pd.DataFrame:
    return pd.DataFrame(list(iter_api(sess, **params)))
