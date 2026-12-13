"""mini-web: 소켓 서버를 띄워 HTML · JSON · POST · 오류 응답을 실제 HTTP로 확인합니다."""
import json
import socket
import urllib.error
import urllib.parse
import urllib.request

import pytest

import server


@pytest.fixture(scope="module")
def base():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return server.start_in_background(port)


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers.get("Content-Type"), r.read().decode()


def test_home_page(base):
    st, ct, body = get(base + "/")
    assert st == 200 and ct.startswith("text/html") and "<title>mini-web</title>" in body


def test_echo_query(base):
    st, _, body = get(base + "/api/echo?msg=" + urllib.parse.quote("안녕"))
    assert st == 200 and json.loads(body)["you_sent"] == "안녕"


def test_post_note_then_list(base):
    req = urllib.request.Request(base + "/api/notes", data=json.dumps({"text": "테스트 메모"}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 201 and json.loads(r.read())["text"] == "테스트 메모"
    assert any(n["text"] == "테스트 메모" for n in json.loads(get(base + "/api/notes")[2]))


@pytest.mark.parametrize("path,code", [("/nowhere", 404), ("/api/notes/1", 405)])
def test_errors(base, path, code):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base + path, timeout=5)
    assert e.value.code == code
