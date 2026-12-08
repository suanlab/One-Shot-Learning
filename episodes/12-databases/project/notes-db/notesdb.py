"""메모 검색 데이터베이스 (#12 데이터베이스 한번에 끝내기)

강의 노트 391개를 SQLite에 넣고 세 가지로 찾습니다.
  1) LIKE      : 글자가 들어 있는지 한 줄씩 훑기 (인덱스 없음)
  2) FTS5      : 전문 검색 인덱스 (trigram, 한국어도 3글자 이상)
  3) 벡터 검색 : 글자 2-gram TF-IDF를 해싱한 벡터 + 코사인 유사도 (표현이 달라도 비슷한 것)
     실제 서비스는 신경망 임베딩 모델로 벡터를 만들지만, 저장하고 찾는 방법은 같습니다.
"""
import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data" / "notes.json"
DIM = 2048

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id    INTEGER PRIMARY KEY,
    code  TEXT NOT NULL UNIQUE,          -- '#03'
    name  TEXT NOT NULL                  -- '파이썬'
);
CREATE TABLE IF NOT EXISTS notes (
    id          INTEGER PRIMARY KEY,
    episode_id  INTEGER NOT NULL REFERENCES episodes(id),
    title       TEXT NOT NULL,
    body        TEXT NOT NULL,
    length      INTEGER NOT NULL CHECK (length >= 0)
);
CREATE INDEX IF NOT EXISTS idx_notes_episode ON notes(episode_id);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(title, body, content='notes', content_rowid='id', tokenize='trigram');
CREATE TABLE IF NOT EXISTS vectors (
    note_id  INTEGER PRIMARY KEY REFERENCES notes(id) ON DELETE CASCADE,
    vec      BLOB NOT NULL                -- float32 × 2048
);
CREATE TABLE IF NOT EXISTS meta (
    key    TEXT PRIMARY KEY,
    value  BLOB
);
"""


def connect(path=":memory:"):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def _counts(text, dim=DIM):
    """글자 2-gram을 dim개의 칸으로 해싱해 셉니다 (공백은 무시)."""
    v = np.zeros(dim, dtype=np.float32)
    t = "".join(text.lower().split())
    for i in range(len(t) - 1):
        v[zlib.crc32(t[i:i + 2].encode()) % dim] += 1
    return v


def embed(text, idf):
    """TF-IDF 벡터: 흔한 조각은 가볍게, 드문 조각은 무겁게. 길이 1로 맞춰 내적 = 코사인 유사도."""
    v = np.log1p(_counts(text)) * idf
    n = np.linalg.norm(v)
    return (v / n if n else v).astype(np.float32)


def load(conn, path=DATA):
    """notes.json을 읽어 episodes · notes · notes_fts · vectors를 채웁니다. 한 트랜잭션으로."""
    notes = json.loads(Path(path).read_text(encoding="utf-8"))
    counts = np.stack([_counts(n["title"] + " " + n["text"]) for n in notes])
    idf = (np.log((1 + len(notes)) / (1 + (counts > 0).sum(0))) + 1).astype(np.float32)
    with conn:                                               # 성공하면 COMMIT, 오류면 ROLLBACK
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('idf', ?)", (idf.tobytes(),))
        for n in notes:
            code, _, name = n["ep"].partition(" ")
            conn.execute("INSERT OR IGNORE INTO episodes(code, name) VALUES (?, ?)", (code, name))
            ep_id = conn.execute("SELECT id FROM episodes WHERE code = ?", (code,)).fetchone()[0]
            conn.execute("INSERT INTO notes(id, episode_id, title, body, length) VALUES (?, ?, ?, ?, ?)",
                         (n["id"], ep_id, n["title"], n["text"], len(n["text"])))
            conn.execute("INSERT INTO vectors(note_id, vec) VALUES (?, ?)",
                         (n["id"], embed(n["title"] + " " + n["text"], idf).tobytes()))
        conn.execute("INSERT INTO notes_fts(notes_fts) VALUES ('rebuild')")
    return len(notes)


def search_like(conn, q, k=5):
    """LIKE '%q%': 모든 행을 처음부터 끝까지 훑습니다."""
    return conn.execute("""SELECT n.id, e.code, n.title FROM notes n JOIN episodes e ON e.id = n.episode_id
                           WHERE n.body LIKE ? OR n.title LIKE ? LIMIT ?""", (f"%{q}%", f"%{q}%", k)).fetchall()


def search_fts(conn, q, k=5):
    """FTS5 전문 검색: 인덱스로 찾고, 관련도(bm25) 순으로."""
    return conn.execute("""SELECT n.id, e.code, n.title, round(bm25(notes_fts), 2) AS score
                           FROM notes_fts JOIN notes n ON n.id = notes_fts.rowid JOIN episodes e ON e.id = n.episode_id
                           WHERE notes_fts MATCH ? ORDER BY score LIMIT ?""", (f'"{q}"', k)).fetchall()


def all_vectors(conn):
    """모든 메모 벡터를 (번호 배열, 행렬)로, 그리고 IDF를 함께 읽어 옵니다."""
    idf = np.frombuffer(conn.execute("SELECT value FROM meta WHERE key = 'idf'").fetchone()[0], dtype=np.float32)
    rows = conn.execute("SELECT note_id, vec FROM vectors ORDER BY note_id").fetchall()
    ids = np.array([r[0] for r in rows])
    mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    return ids, mat, idf


def search_vector(conn, q, k=5, _cache={}):
    """벡터 검색: 질문을 임베딩하고 모든 메모와 코사인 유사도(= 내적)를 계산해 가까운 순으로."""
    key = id(conn)
    if key not in _cache:
        _cache[key] = all_vectors(conn)
    ids, mat, idf = _cache[key]
    sims = mat @ embed(q, idf)
    top = np.argsort(-sims)[:k]
    out = []
    for i in top:
        r = conn.execute("""SELECT n.id, e.code, n.title FROM notes n JOIN episodes e ON e.id = n.episode_id
                            WHERE n.id = ?""", (int(ids[i]),)).fetchone()
        out.append((r["id"], r["code"], r["title"], round(float(sims[i]), 3)))
    return out


def stats(conn):
    return conn.execute("""SELECT e.code, e.name, COUNT(*) AS notes, ROUND(AVG(n.length)) AS avg_len
                           FROM notes n JOIN episodes e ON e.id = n.episode_id
                           GROUP BY e.id ORDER BY e.code""").fetchall()
