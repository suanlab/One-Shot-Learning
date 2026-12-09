"""HTML에서 필요한 값만 꺼내기 (BeautifulSoup + CSS 선택자)."""
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup


def to_int(text: str) -> int:
    """'18,000원' · '₩ 18,000' · '332쪽' → 숫자만."""
    digits = re.sub(r"[^0-9]", "", text or "")
    return int(digits) if digits else 0


def soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def parse_list(html: str, base: str = "") -> list[dict]:
    """목록 페이지의 책 카드 → dict 목록."""
    rows = []
    for li in soup(html).select("ul.book-list > li.book"):
        a = li.select_one("a.title")
        rating = li.select_one(".rating")
        star = next((c for c in (rating.get("class", []) if rating else []) if c.startswith("star-")), "star-0")
        stock = li.select_one(".stock")
        rows.append(dict(
            id=int(li["data-id"]),
            title=a.get_text(strip=True),
            url=urljoin(base, a["href"]),
            author=li.select_one(".author").get_text(strip=True) if li.select_one(".author") else "",
            price=to_int(li.select_one(".price").get_text()),
            rating=int(star.split("-")[1]),
            in_stock=bool(stock) and "in" in stock.get("class", []),
        ))
    return rows


def next_page(html: str, base: str = "") -> str | None:
    """「다음 ›」 링크가 있으면 그 주소, 마지막 쪽이면 None."""
    a = soup(html).select_one("nav.pager a.next")
    return urljoin(base, a["href"]) if a else None


def parse_detail(html: str) -> dict:
    """상세 페이지의 정보 표(th → td)를 dict로."""
    s = soup(html)
    info = {tr.th.get_text(strip=True): tr.td.get_text(strip=True) for tr in s.select("table.info tr")}
    return dict(
        title=s.select_one("h1.book-title").get_text(strip=True),
        isbn=info.get("ISBN", ""), publisher=info.get("출판사", ""), category=info.get("분야", ""),
        pages=to_int(info.get("쪽수", "")), published=info.get("출간일", ""),
        price=to_int(info.get("값", "")), stock=to_int(info.get("재고", "")),
    )
