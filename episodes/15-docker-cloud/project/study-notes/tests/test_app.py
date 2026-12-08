import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app  # noqa: E402


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path / "test.db"))


def test_empty_list(client):
    r = client.get("/api/notes")
    assert r.status_code == 200
    assert r.json() == []


def test_add_and_get(client):
    r = client.post("/api/notes", json={"title": " 박스 모델 ", "tag": "CSS", "body": "안쪽부터 4겹"})
    assert r.status_code == 201
    note = r.json()
    assert note["title"] == "박스 모델"          # 앞뒤 공백은 지움
    assert note["starred"] is False
    assert client.get(f"/api/notes/{note['id']}").json()["tag"] == "CSS"


@pytest.mark.parametrize("bad", [{"title": ""}, {"title": "가" * 81}, {"body": "제목 없음"}, {"title": 3, "tag": []}])
def test_validation(client, bad):
    assert client.post("/api/notes", json=bad).status_code == 422


def test_search_and_tag(client):
    for t, tag in [("Flexbox", "CSS"), ("Grid", "CSS"), ("fetch", "JS")]:
        client.post("/api/notes", json={"title": t, "tag": tag})
    assert [n["title"] for n in client.get("/api/notes", params={"q": "f"}).json()] == ["fetch", "Flexbox"]
    assert len(client.get("/api/notes", params={"tag": "CSS"}).json()) == 2


def test_star_moves_to_top(client):
    a = client.post("/api/notes", json={"title": "A"}).json()
    client.post("/api/notes", json={"title": "B"})
    client.patch(f"/api/notes/{a['id']}", json={"starred": True})
    assert client.get("/api/notes").json()[0]["title"] == "A"


def test_delete_and_404(client):
    n = client.post("/api/notes", json={"title": "지울 노트"}).json()
    assert client.delete(f"/api/notes/{n['id']}").status_code == 204
    assert client.get(f"/api/notes/{n['id']}").status_code == 404
    assert client.delete(f"/api/notes/{n['id']}").status_code == 404


def test_sql_injection_is_just_text(client):
    client.post("/api/notes", json={"title": "안전"})
    r = client.get("/api/notes", params={"q": "' OR 1=1 --"})
    assert r.status_code == 200 and r.json() == []


def test_html_is_stored_as_text(client):
    n = client.post("/api/notes", json={"title": "<script>alert(1)</script>"}).json()
    assert n["title"] == "<script>alert(1)</script>"   # 화면에서는 textContent로 넣어 실행되지 않음


def test_stats(client):
    for t, tag in [("a", "CSS"), ("b", "CSS"), ("c", "")]:
        client.post("/api/notes", json={"title": t, "tag": tag})
    assert client.get("/api/stats").json() == {"total": 3, "tags": {"CSS": 2, "(없음)": 1}}


def test_static_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "스터디 노트" in r.text


def test_healthz(client):
    client.post("/api/notes", json={"title": "a"})
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["notes"] == 1


def test_db_path_from_env(tmp_path, monkeypatch):
    db = tmp_path / "sub" / "env.db"
    monkeypatch.setenv("NOTES_DB", str(db))
    TestClient(create_app()).post("/api/notes", json={"title": "환경 변수"})
    assert db.exists()                        # 폴더까지 만들어 그 자리에 저장


def test_access_log(client, caplog):
    import json
    import logging
    with caplog.at_level(logging.INFO, logger="study-notes"):
        client.get("/api/notes")
    line = json.loads(caplog.records[-1].getMessage())
    assert line["method"] == "GET" and line["path"] == "/api/notes" and line["status"] == 200
