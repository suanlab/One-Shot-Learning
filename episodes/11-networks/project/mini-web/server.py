"""소켓으로 만든 작은 웹 서버 (#11 네트워크 한번에 끝내기)

http.server 같은 도구 없이 socket만으로 HTTP를 직접 읽고 씁니다.
  /                  HTML 페이지
  /api/time          지금 시각 (JSON)
  /api/echo?msg=...  받은 글자를 돌려줌 (JSON)
  /api/notes         GET: 메모 목록 · POST: 메모 추가 (JSON)
  /api/stream        LLM처럼 한 단어씩 흘려보내기 (Server-Sent Events)
  /api/slow?ms=200   일부러 늦게 답하기 (DB 조회 · 모델 추론 같은 일을 흉내)

uv run server.py --port 8000
"""
import argparse
import json
import socket
import threading
import time
from datetime import datetime
from urllib.parse import parse_qs, unquote, urlsplit

NOTES = [{"id": 1, "text": "네트워크는 계층으로 나눠 생각한다"}]
LOCK = threading.Lock()
STATUS = {200: "OK", 201: "Created", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed"}

PAGE = """<!doctype html><meta charset="utf-8"><title>mini-web</title>
<h1>소켓으로 만든 웹 서버</h1>
<p>이 페이지는 파이썬 socket이 직접 보낸 HTTP 응답입니다.</p>
<ul><li><a href="/api/time">/api/time</a></li><li><a href="/api/echo?msg=안녕">/api/echo?msg=안녕</a></li>
<li><a href="/api/notes">/api/notes</a></li><li><a href="/api/stream">/api/stream</a></li></ul>"""


def read_request(conn):
    """요청 줄 · 헤더 · 본문을 읽어 (메서드, 경로, 헤더, 본문)을 돌려줍니다."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            return None
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.decode("utf-8", "replace").split("\r\n")
    method, target, _version = lines[0].split(" ", 2)
    headers = {}
    for line in lines[1:]:
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    need = int(headers.get("content-length", 0))
    while len(body) < need:
        body += conn.recv(4096)
    return method, target, headers, body


def respond(conn, status, body, ctype="application/json; charset=utf-8"):
    if not isinstance(body, bytes):
        body = (json.dumps(body, ensure_ascii=False) if not isinstance(body, str) else body).encode("utf-8")
    head = (f"HTTP/1.1 {status} {STATUS[status]}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n")
    conn.sendall(head.encode() + body)


def stream(conn, text="네트워크 위로 토큰이 하나씩 흘러갑니다", delay=0.15):
    """Server-Sent Events: 연결을 열어 둔 채 「data: ...」 줄을 조금씩 보냅니다 (LLM 스트리밍 방식)."""
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")
    for word in text.split():
        conn.sendall(f"data: {json.dumps({'token': word}, ensure_ascii=False)}\n\n".encode())
        time.sleep(delay)
    conn.sendall(b"data: [DONE]\n\n")


def handle(conn, addr, log):
    with conn:
        req = read_request(conn)
        if req is None:
            return
        method, target, headers, body = req
        url = urlsplit(target)
        path, query = unquote(url.path), parse_qs(url.query)
        if log:
            print(f"{addr[0]}:{addr[1]}  {method} {target}", flush=True)
        if path == "/":
            respond(conn, 200, PAGE, "text/html; charset=utf-8")
        elif path == "/api/time":
            respond(conn, 200, {"now": datetime.now().isoformat(timespec="seconds")})
        elif path == "/api/echo":
            respond(conn, 200, {"you_sent": query.get("msg", [""])[0], "user_agent": headers.get("user-agent", "")})
        elif path == "/api/notes" and method == "GET":
            with LOCK:
                respond(conn, 200, NOTES)
        elif path == "/api/notes" and method == "POST":
            try:
                text = json.loads(body or b"{}")["text"]
            except (ValueError, KeyError):
                return respond(conn, 400, {"error": "JSON 본문에 text가 필요합니다"})
            with LOCK:
                note = {"id": len(NOTES) + 1, "text": text}
                NOTES.append(note)
            respond(conn, 201, note)
        elif path.startswith("/api/notes"):
            respond(conn, 405, {"error": f"{method}는 지원하지 않습니다"})
        elif path == "/api/slow":
            ms = min(int(query.get("ms", ["200"])[0]), 2000)
            time.sleep(ms / 1000)
            respond(conn, 200, {"waited_ms": ms})
        elif path == "/api/stream":
            stream(conn)
        else:
            respond(conn, 404, {"error": f"{path}는 없습니다"})


def serve(host="127.0.0.1", port=8000, log=True, ready=None):
    """연결이 올 때마다 스레드 하나로 처리합니다. ready(threading.Event)를 주면 준비되면 알립니다."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.listen()
        if log:
            print(f"http://{host}:{port} 에서 기다리는 중 (끝내려면 Ctrl+C)", flush=True)
        if ready:
            ready.set()
        while True:
            conn, addr = s.accept()
            threading.Thread(target=handle, args=(conn, addr, log), daemon=True).start()


def start_in_background(port=8000, log=False):
    """노트북에서 쓰기: 서버를 백그라운드 스레드로 띄우고 바로 돌아옵니다."""
    ready = threading.Event()
    threading.Thread(target=serve, kwargs=dict(port=port, log=log, ready=ready), daemon=True).start()
    ready.wait(5)
    return f"http://127.0.0.1:{port}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="소켓으로 만든 작은 웹 서버")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    a = p.parse_args()
    try:
        serve(a.host, a.port)
    except KeyboardInterrupt:
        print("\n끝냅니다")
