"""같은 「메모 앱」 두 벌: 구멍이 숭숭 난 것과 막은 것.

둘 다 회원 가입 · 로그인 · 내 메모 검색 · 메모 보기(HTML) · 메모 하나 꺼내기를 합니다.
공격 코드는 tests/test_attacks.py와 main.py attack에 있습니다. 내 컴퓨터 안에서만 연습하세요.
"""
from __future__ import annotations

import html
import sqlite3
from collections import defaultdict

from . import passwords

SEED = [  # (이름, 비밀번호, [(제목, 내용)])
    ("admin", "Adm!n-2027-seclab", [("관리자 메모", "백업 서버 비밀번호는 금고에")]),
    ("suan", "suan-pass-2027", [("강의 준비", "#17 보안 편 녹화"), ("장보기", "우유 · 달걀")]),
    ("guest", "guest12345", [("안녕하세요", "<b>반가워요</b>")]),
]


class _Base:
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript("""
            CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT UNIQUE, pw TEXT);
            CREATE TABLE notes (id INTEGER PRIMARY KEY, owner INTEGER, title TEXT, body TEXT);""")
        for name, pw, notes in SEED:
            uid = self.register(name, pw)
            for title, body in notes:
                self.add_note(uid, title, body)

    def add_note(self, uid: int, title: str, body: str) -> int:
        cur = self.db.execute("INSERT INTO notes (owner, title, body) VALUES (?, ?, ?)", (uid, title, body))
        return cur.lastrowid


class VulnerableApp(_Base):
    """✘ 하면 안 되는 것들만 모았습니다."""

    def register(self, name: str, pw: str) -> int:
        return self.db.execute(f"INSERT INTO users (name, pw) VALUES ('{name}', '{pw}')").lastrowid   # 평문 저장

    def login(self, name: str, pw: str) -> int | None:
        row = self.db.execute(f"SELECT id FROM users WHERE name = '{name}' AND pw = '{pw}'").fetchone()  # 글자를 이어 붙인 SQL
        return row[0] if row else None

    def search(self, uid: int, q: str) -> list[str]:
        sql = f"SELECT title FROM notes WHERE owner = {uid} AND title LIKE '%{q}%'"
        return [r[0] for r in self.db.execute(sql).fetchall()]

    def render(self, note_id: int) -> str:
        title, body = self.db.execute("SELECT title, body FROM notes WHERE id = ?", (note_id,)).fetchone()
        return f"<h2>{title}</h2><p>{body}</p>"                     # 사용자가 쓴 글을 그대로 HTML에

    def get_note(self, uid: int, note_id: int) -> dict | None:
        row = self.db.execute("SELECT owner, title, body FROM notes WHERE id = ?", (note_id,)).fetchone()  # 주인 확인 없음
        return dict(owner=row[0], title=row[1], body=row[2]) if row else None


class SecureApp(_Base):
    """✔ 같은 기능, 막은 버전."""

    MAX_FAILS = 5

    def __init__(self):
        self.fails = defaultdict(int)
        super().__init__()

    def register(self, name: str, pw: str) -> int:
        if len(pw) < 10:
            raise ValueError("비밀번호는 10자 이상")
        return self.db.execute("INSERT INTO users (name, pw) VALUES (?, ?)", (name, passwords.hash_password(pw))).lastrowid

    def login(self, name: str, pw: str) -> int | None:
        if self.fails[name] >= self.MAX_FAILS:                         # 여러 번 틀리면 잠금
            return None
        row = self.db.execute("SELECT id, pw FROM users WHERE name = ?", (name,)).fetchone()  # 자리표시자(?)
        if row and passwords.verify_password(pw, row[1]):
            self.fails[name] = 0
            return row[0]
        self.fails[name] += 1
        return None

    def search(self, uid: int, q: str) -> list[str]:
        sql = "SELECT title FROM notes WHERE owner = ? AND title LIKE ?"
        return [r[0] for r in self.db.execute(sql, (uid, f"%{q}%")).fetchall()]

    def render(self, note_id: int) -> str:
        title, body = self.db.execute("SELECT title, body FROM notes WHERE id = ?", (note_id,)).fetchone()
        return f"<h2>{html.escape(title)}</h2><p>{html.escape(body)}</p>"   # < > " ' &를 글자로 바꿈

    def get_note(self, uid: int, note_id: int) -> dict | None:
        row = self.db.execute("SELECT owner, title, body FROM notes WHERE id = ? AND owner = ?", (note_id, uid)).fetchone()
        return dict(owner=row[0], title=row[1], body=row[2]) if row else None     # 남의 메모는 「없음」
