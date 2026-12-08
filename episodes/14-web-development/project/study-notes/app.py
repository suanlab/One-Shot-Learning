"""스터디 노트: FastAPI + SQLite로 만든 작은 웹 서비스 (#14 웹 개발 한번에 끝내기)

실행:  uv run app.py            → 브라우저에서 http://127.0.0.1:8000
API 문서: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

HERE = Path(__file__).parent
SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    title   TEXT    NOT NULL,
    body    TEXT    NOT NULL DEFAULT '',
    tag     TEXT    NOT NULL DEFAULT '',
    starred INTEGER NOT NULL DEFAULT 0,
    created TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""


class NoteIn(BaseModel):
    """새 노트: 받을 때 모양과 규칙을 검사합니다 (규칙에 안 맞으면 422)."""
    title: str = Field(min_length=1, max_length=80)
    body: str = Field(default="", max_length=2000)
    tag: str = Field(default="", max_length=20)

    @field_validator("title", "tag")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


class NotePatch(BaseModel):
    starred: bool


class Note(NoteIn):
    id: int
    starred: bool
    created: str


def create_app(db_path: str | Path = HERE / "notes.db") -> FastAPI:
    app = FastAPI(title="스터디 노트 API", version="1.0.0")

    def db() -> sqlite3.Connection:
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        return con

    with closing(db()) as con:
        con.executescript(SCHEMA)

    def row(r: sqlite3.Row) -> Note:
        return Note(**{**dict(r), "starred": bool(r["starred"])})

    @app.get("/api/notes", response_model=list[Note])
    def list_notes(q: str = Query("", max_length=50), tag: str = ""):
        sql, args = "SELECT * FROM notes WHERE (title LIKE ? OR body LIKE ?)", [f"%{q}%", f"%{q}%"]
        if tag:
            sql += " AND tag = ?"
            args.append(tag)
        with closing(db()) as con:          # ? 자리 표시자: 입력을 SQL 글자에 붙이지 않음 (#12)
            return [row(r) for r in con.execute(sql + " ORDER BY starred DESC, id DESC", args)]

    @app.post("/api/notes", response_model=Note, status_code=201)
    def add_note(note: NoteIn):
        with closing(db()) as con, con:
            cur = con.execute("INSERT INTO notes (title, body, tag) VALUES (?, ?, ?)",
                              (note.title, note.body, note.tag))
            return row(con.execute("SELECT * FROM notes WHERE id = ?", (cur.lastrowid,)).fetchone())

    @app.get("/api/notes/{note_id}", response_model=Note)
    def get_note(note_id: int):
        with closing(db()) as con:
            r = con.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if r is None:
            raise HTTPException(404, "그런 노트가 없습니다")
        return row(r)

    @app.patch("/api/notes/{note_id}", response_model=Note)
    def star_note(note_id: int, patch: NotePatch):
        with closing(db()) as con, con:
            if con.execute("UPDATE notes SET starred = ? WHERE id = ?", (int(patch.starred), note_id)).rowcount == 0:
                raise HTTPException(404, "그런 노트가 없습니다")
            return row(con.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone())

    @app.delete("/api/notes/{note_id}", status_code=204)
    def delete_note(note_id: int):
        with closing(db()) as con, con:
            if con.execute("DELETE FROM notes WHERE id = ?", (note_id,)).rowcount == 0:
                raise HTTPException(404, "그런 노트가 없습니다")

    @app.get("/api/stats")
    def stats():
        with closing(db()) as con:
            tags = con.execute("SELECT tag, COUNT(*) AS n FROM notes GROUP BY tag ORDER BY n DESC").fetchall()
            total = con.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        return {"total": total, "tags": {t["tag"] or "(없음)": t["n"] for t in tags}}

    # API가 아닌 주소는 static 폴더의 화면(HTML · CSS · JS)을 돌려줍니다
    app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
