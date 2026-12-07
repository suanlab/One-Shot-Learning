"""소켓으로 만든 HTTP 클라이언트 (#11 네트워크 한번에 끝내기)

requests나 urllib 없이 socket으로 HTTP 요청을 글자 그대로 보내고 응답을 읽습니다.
보낸 요청과 받은 응답을 그대로 보여 줘서 HTTP가 「약속된 형식의 글자」라는 것을 확인합니다.

uv run client.py http://127.0.0.1:8000/api/time
uv run client.py http://127.0.0.1:8000/api/notes --post "새 메모"
uv run client.py http://127.0.0.1:8000/api/stream
"""
import argparse
import json
import socket
import time
from urllib.parse import urlsplit


def request(url, method="GET", body=None, show=True):
    """HTTP/1.1 요청을 보내고 (상태 코드, 헤더, 본문 바이트, 걸린 시간)을 돌려줍니다."""
    u = urlsplit(url)
    host, port = u.hostname, u.port or 80
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else b""
    lines = [f"{method} {path} HTTP/1.1", f"Host: {host}:{port}", "User-Agent: mini-client/1.0", "Connection: close"]
    if data:
        lines += ["Content-Type: application/json", f"Content-Length: {len(data)}"]
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode() + data
    if show:
        print("─── 보낸 요청 ───")
        print(raw.decode().replace("\r\n", "↵\n"))
    t = time.perf_counter()
    with socket.create_connection((host, port), timeout=10) as s:   # TCP 연결 (3단계 악수)
        s.sendall(raw)
        resp = b""
        while chunk := s.recv(4096):
            resp += chunk
    dt = time.perf_counter() - t
    head, _, content = resp.partition(b"\r\n\r\n")
    head_lines = head.decode().split("\r\n")
    status = int(head_lines[0].split()[1])
    headers = dict(line.split(": ", 1) for line in head_lines[1:])
    if show:
        print("─── 받은 응답 ───")
        print(head.decode().replace("\r\n", "↵\n") + "↵\n↵")
        print(content.decode("utf-8", "replace"))
        print(f"─── {dt * 1000:.1f} ms ───")
    return status, headers, content, dt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="소켓으로 만든 HTTP 클라이언트")
    p.add_argument("url")
    p.add_argument("--post", help="이 글자를 메모로 POST")
    a = p.parse_args()
    if a.post:
        request(a.url, "POST", {"text": a.post})
    else:
        request(a.url)
