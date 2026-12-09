"""연습 서점 「수안책방」 웹 서버 — 내 컴퓨터 안에서만 도는 수집 연습장.

진짜 사이트에 연습 요청을 보내지 않도록, 수집에서 만나는 상황을 모두 여기에 모았습니다.

    /                   첫 화면 (보낸 User-Agent를 보여 줌)
    /robots.txt         수집 규칙 (/admin/ · /cart 금지, Crawl-delay 1)
    /books?page=N       책 목록 (한 쪽에 12권, 4쪽) · &category=데이터
    /books/<id>         책 상세 (정보 표 · 소개)
    /best               베스트셀러 <table>
    /old                옛날식 EUC-KR 페이지 (글자 깨짐 연습)
    /api/books          JSON API (?page · size · category, next 주소)
    /api/books/<id>     책 하나 JSON
    /api/sales          X-API-Key 헤더가 있어야 하는 API
    /limited            1초에 2번을 넘으면 429 Too Many Requests (Retry-After)
    /flaky              처음 두 번은 503, 세 번째부터 200
    /slow               2초 뒤에 응답 (timeout 연습)
    /login · /mypage    로그인 폼(CSRF 토큰) · 쿠키가 있어야 보이는 주문 내역
    /js-books           자바스크립트가 API를 불러 그리는 목록
    /admin/             robots.txt가 막아 둔 곳

    from practice_site import server
    site = server.start()        # 빈 포트에서 백그라운드로 시작
    site.url                     # 'http://127.0.0.1:54321'
    site.day = 1                 # 하루 지나기 (값 · 재고가 바뀜)
    site.stop()
"""
import html
import json
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse, urlencode

from . import data

USERS = {"demo": "suan1234"}          # 연습용 계정 (이 서버에만 있음)
API_KEY = "demo-key-24"                 # 연습용 API 키

ROBOTS = """User-agent: *
Disallow: /admin/
Disallow: /cart
Crawl-delay: 1

User-agent: BadBot
Disallow: /
"""

CSS = """body{font-family:'Noto Sans KR',sans-serif;margin:0;color:#1A1F36;background:#fff}
header{background:#003096;color:#fff;padding:14px 24px}header a{color:#fff;margin-right:16px;text-decoration:none}
main{padding:18px 24px}.book-list{list-style:none;padding:0;display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.book{border:1px solid #CFDDFB;border-radius:10px;padding:10px 12px}.title{font-weight:700;color:#003096}
.price{color:#C2410C;font-weight:700}.rating{color:#FCC000}.stock.out{color:#7F8796}
.pager a{margin-right:8px}table{border-collapse:collapse}th,td{border:1px solid #CFDDFB;padding:4px 10px}"""


def page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{html.escape(title)} - 수안책방</title>'
            f'<style>{CSS}</style></head><body><header><b>수안책방</b> &nbsp; <a href="/books">도서 목록</a>'
            f'<a href="/best">베스트셀러</a><a href="/login">로그인</a></header><main>{body}</main></body></html>')


def won(n: int) -> str:
    return f"{n:,}원"


def book_card(b: dict) -> str:
    stars = "★" * b["rating"] + "☆" * (5 - b["rating"])
    stock = '<p class="stock in">재고 있음</p>' if b["stock"] else '<p class="stock out">품절</p>'
    return (f'<li class="book" data-id="{b["id"]}"><a class="title" href="/books/{b["id"]}">{html.escape(b["title"])}</a>'
            f'<p class="author">{b["author"]}</p><p class="price">{won(b["price"])}</p>'
            f'<p class="rating star-{b["rating"]}" title="별점 {b["rating"]}">{stars}</p>{stock}</li>')


class Site:
    def __init__(self):
        self.day = 0
        self.log: list[tuple[float, str, str, int]] = []        # (시각, 주소, User-Agent, 상태)
        self.hits: dict[str, list[float]] = {}                  # /limited 요청 시각
        self.flaky: dict[str, int] = {}
        self.sessions: dict[str, str] = {}
        self.csrf: set[str] = set()
        self.httpd = None
        self.url = ""

    # ---------------------------------------------------------------- 책 고르기
    def books(self, category: str | None = None) -> list[dict]:
        bs = data.snapshot(self.day)
        return [b for b in bs if not category or b["category"] == category]

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def make_handler(site: Site):
    class H(BaseHTTPRequestHandler):
        server_version = "SuanBooks/1.0"

        def log_message(self, *a):        # 터미널에 접속 기록을 찍지 않음
            pass

        # ------------------------------------------------------------ 보내기
        def send(self, status: int, body: str | bytes, ctype="text/html; charset=utf-8", headers=None):
            raw = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)
            site.log.append((time.time(), self.path, self.headers.get("User-Agent", ""), status))

        def json(self, status: int, obj, headers=None):
            self.send(status, json.dumps(obj, ensure_ascii=False, indent=1), "application/json; charset=utf-8", headers)

        def cookie(self, name: str) -> str | None:
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == name:
                    return v
            return None

        # ------------------------------------------------------------ GET
        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            p = u.path.rstrip("/") or "/"
            client = self.client_address[0] + "|" + (self.headers.get("User-Agent") or "")
            if p == "/":
                ua = html.escape(self.headers.get("User-Agent", "(없음)"))
                return self.send(200, page("첫 화면", f'<h1>수안책방에 오신 것을 환영합니다</h1><p>책 {data.N_BOOKS}권 · '
                                         f'<a href="/books">도서 목록</a> · <a href="/js-books">자바스크립트 버전</a></p>'
                                         f'<p id="ua">당신의 User-Agent: <code>{ua}</code></p>'))
            if p == "/robots.txt":
                return self.send(200, ROBOTS, "text/plain; charset=utf-8")
            if p == "/books":
                cat = q.get("category")
                bs = site.books(cat)
                n = max(1, -(-len(bs) // data.PER_PAGE))
                pg = min(max(int(q.get("page", 1) or 1), 1), n)
                items = bs[(pg - 1) * data.PER_PAGE: pg * data.PER_PAGE]
                extra = {"category": cat} if cat else {}
                link = lambda i: "/books?" + urlencode({**extra, "page": i})
                pager = "".join(f'<a href="{link(i)}"{" class=current" if i == pg else ""}>{i}</a>' for i in range(1, n + 1))
                if pg < n:
                    pager += f'<a class="next" href="{link(pg + 1)}">다음 ›</a>'
                cats = " · ".join(f'<a href="/books?{urlencode({"category": c})}">{c}</a>' for c in data.CATEGORIES)
                body = (f'<h1>도서 목록</h1><p class="cats">{cats}</p><p class="count">{len(bs)}권 중 {pg}쪽</p>'
                        f'<ul class="book-list">{"".join(book_card(b) for b in items)}</ul><nav class="pager">{pager}</nav>')
                return self.send(200, page("도서 목록", body))
            if p.startswith("/books/"):
                b = next((b for b in site.books() if str(b["id"]) == p.split("/")[-1]), None)
                if not b:
                    return self.send(404, page("없음", "<h1>404 · 그런 책이 없습니다</h1>"))
                rows = [("ISBN", b["isbn"]), ("출판사", b["publisher"]), ("분야", b["category"]), ("쪽수", f'{b["pages"]}쪽'),
                        ("출간일", b["published"]), ("값", won(b["price"])), ("재고", f'{b["stock"]}권')]
                table = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
                body = (f'<h1 class="book-title">{html.escape(b["title"])}</h1><p class="author">{b["author"]} 지음</p>'
                        f'<table class="info">{table}</table><div class="desc"><p>{b["category"]} 분야의 {b["pages"]}쪽짜리 책입니다. '
                        f'(연습용으로 지어낸 책)</p></div><p><a href="/books">← 목록으로</a></p>')
                return self.send(200, page(b["title"], body))
            if p == "/best":
                top = sorted(site.books(), key=lambda b: (-b["rating"], -b["pages"]))[:10]
                rows = "".join(f'<tr><td>{i}</td><td>{html.escape(b["title"])}</td><td>{b["author"]}</td><td>{won(b["price"])}</td>'
                               f'<td>{(11 - i) * 137:,}</td></tr>' for i, b in enumerate(top, 1))
                body = (f'<h1>이번 주 베스트셀러</h1><table id="best"><thead><tr><th>순위</th><th>제목</th><th>지은이</th>'
                        f'<th>값</th><th>판매량</th></tr></thead><tbody>{rows}</tbody></table>')
                return self.send(200, page("베스트셀러", body))
            if p == "/old":
                body = ('<html><head><title>공지사항</title></head><body><h1>수안책방 공지사항</h1>'
                        '<p>2003년에 만든 옛날 게시판입니다. 이 페이지는 EUC-KR로 저장되어 있습니다.</p></body></html>')
                return self.send(200, body.encode("euc-kr"), "text/html")          # charset을 일부러 빠뜨림
            if p == "/api/books":
                cat = q.get("category")
                bs = site.books(cat)
                size = min(max(int(q.get("size", 10) or 10), 1), 50)
                pg = max(int(q.get("page", 1) or 1), 1)
                items = bs[(pg - 1) * size: pg * size]
                more = pg * size < len(bs)
                nxt = "/api/books?" + urlencode({**({"category": cat} if cat else {}), "page": pg + 1, "size": size}) if more else None
                keep = ("id", "title", "author", "category", "price", "rating", "stock")
                return self.json(200, {"page": pg, "size": size, "total": len(bs), "next": nxt,
                                       "items": [{k: b[k] for k in keep} for b in items]})
            if p.startswith("/api/books/"):
                b = next((b for b in site.books() if str(b["id"]) == p.split("/")[-1]), None)
                if not b:
                    return self.json(404, {"error": "not found"})
                return self.json(200, {k: v for k, v in b.items() if not k.startswith("base_")})
            if p == "/api/sales":
                if self.headers.get("X-API-Key") != API_KEY:
                    return self.json(401, {"error": "X-API-Key 헤더가 없거나 틀렸습니다"})
                return self.json(200, {"day": site.day, "sales": [{"category": c, "copies": 120 + 37 * i + 11 * site.day}
                                                                for i, c in enumerate(data.CATEGORIES)]})
            if p == "/limited":
                now = time.time()
                hs = [t for t in site.hits.get(client, []) if now - t < 1]
                if len(hs) >= 2:
                    site.hits[client] = hs
                    return self.send(429, page("너무 많은 요청", "<h1>429 · 천천히 와 주세요</h1>"), headers={"Retry-After": "1"})
                site.hits[client] = hs + [now]
                return self.send(200, page("통과", f"<h1>통과</h1><p>{time.strftime('%H:%M:%S')}</p>"))
            if p == "/flaky":
                site.flaky[client] = site.flaky.get(client, 0) + 1
                if site.flaky[client] <= 2:
                    return self.send(503, page("점검 중", "<h1>503 · 잠시 후 다시</h1>"))
                return self.send(200, page("성공", "<h1>성공</h1>"))
            if p == "/slow":
                time.sleep(2)
                return self.send(200, page("느린 페이지", "<h1>2초 걸렸습니다</h1>"))
            if p == "/login":
                tok = secrets.token_hex(8)
                site.csrf.add(tok)
                body = ('<h1>로그인</h1><form method="post" action="/login">'
                        f'<input type="hidden" name="csrf_token" value="{tok}">'
                        '<p><label>아이디 <input name="username"></label></p>'
                        '<p><label>비밀번호 <input name="password" type="password"></label></p>'
                        '<button>로그인</button></form><p>연습 계정: demo / suan1234</p>')
                return self.send(200, page("로그인", body))
            if p == "/mypage":
                user = site.sessions.get(self.cookie("session") or "")
                if not user:
                    return self.send(302, "", headers={"Location": "/login"})
                rows = "".join(f'<tr><td>2027-05-{10 + i:02d}</td><td>{html.escape(b["title"])}</td><td>{won(b["price"])}</td></tr>'
                               for i, b in enumerate(site.books()[3:6]))
                body = (f'<h1>{user}님의 주문 내역</h1><table id="orders"><thead><tr><th>날짜</th><th>책</th><th>값</th></tr>'
                        f'</thead><tbody>{rows}</tbody></table>')
                return self.send(200, page("내 페이지", body))
            if p == "/js-books":
                body = ('<h1>도서 목록 (자바스크립트)</h1><ul class="book-list" id="app"><li>불러오는 중…</li></ul>'
                        '<script>fetch("/api/books?size=12").then(r => r.json()).then(d => {'
                        'document.getElementById("app").innerHTML = d.items.map(b => '
                        '`<li class="book" data-id="${b.id}"><a class="title" href="/books/${b.id}">${b.title}</a>'
                        '<p class="price">${b.price.toLocaleString()}원</p></li>`).join("");});</script>')
                return self.send(200, page("도서 목록 (JS)", body))
            if p.startswith("/admin"):
                return self.send(403, page("관리자", "<h1>403 · 관리자 전용</h1>"))
            return self.send(404, page("없음", "<h1>404 · 페이지가 없습니다</h1>"))

        # ------------------------------------------------------------ POST
        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            form = {k: v[-1] for k, v in parse_qs(self.rfile.read(n).decode("utf-8")).items()}
            if u.path == "/login":
                tok = form.get("csrf_token", "")
                if tok not in site.csrf:
                    return self.send(403, page("거부", "<h1>403 · CSRF 토큰이 없거나 틀렸습니다</h1>"))
                site.csrf.discard(tok)
                if USERS.get(form.get("username", "")) != form.get("password"):
                    return self.send(401, page("실패", "<h1>아이디나 비밀번호가 틀렸습니다</h1>"))
                sid = secrets.token_hex(12)
                site.sessions[sid] = form["username"]
                return self.send(302, "", headers={"Location": "/mypage", "Set-Cookie": f"session={sid}; Path=/; HttpOnly"})
            return self.send(404, page("없음", "<h1>404</h1>"))

    return H


class QuietServer(ThreadingHTTPServer):
    """시간 초과로 먼저 끊고 간 연결(BrokenPipe)은 조용히 넘깁니다."""
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def start(port: int = 0, day: int = 0, host: str = "127.0.0.1") -> Site:
    """서버를 백그라운드 스레드로 시작합니다. port=0이면 빈 포트를 고릅니다."""
    site = Site()
    site.day = day
    site.httpd = QuietServer((host, port), make_handler(site))
    site.url = f"http://{host}:{site.httpd.server_address[1]}"
    threading.Thread(target=site.httpd.serve_forever, daemon=True).start()
    return site
