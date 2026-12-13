"""notes-db: 스키마 적재 · LIKE · FTS5 · 벡터 검색 · 통계를 확인합니다."""
import pytest

import notesdb


@pytest.fixture(scope="module")
def conn():
    c = notesdb.connect()
    assert notesdb.load(c) > 0
    return c


def test_like_and_fts_find_the_word(conn):
    like = {r[0] for r in notesdb.search_like(conn, "인덱스", k=50)}
    fts = {r[0] for r in notesdb.search_fts(conn, "인덱스", k=50)}
    assert like and fts and (like & fts)


def test_vector_search_returns_k(conn):
    res = notesdb.search_vector(conn, "데이터베이스 인덱스", k=5)
    assert len(res) == 5


def test_stats_counts_every_note(conn):
    total = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    assert sum(r[2] for r in notesdb.stats(conn)) == total
