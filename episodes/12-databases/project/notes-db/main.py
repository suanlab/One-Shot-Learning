"""메모 검색 데이터베이스 실행기 (#12 데이터베이스 한번에 끝내기)

uv run main.py build                    # data/notes.json → notes.db
uv run main.py search "포인터"           # FTS5 전문 검색
uv run main.py search "포인터" --like    # LIKE로 훑기 (비교용)
uv run main.py similar "변수를 담는 상자" # 벡터 검색: 뜻이 비슷한 메모
uv run main.py stats                    # 편별 메모 수
uv run main.py sql "SELECT COUNT(*) FROM notes"
"""
import argparse
import time
from pathlib import Path

import notesdb

DB = Path(__file__).parent / "notes.db"


def main():
    p = argparse.ArgumentParser(description="메모 검색 데이터베이스")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="notes.json으로 notes.db 만들기")
    s = sub.add_parser("search", help="키워드 검색")
    s.add_argument("q")
    s.add_argument("--like", action="store_true", help="FTS 대신 LIKE로")
    v = sub.add_parser("similar", help="벡터 검색")
    v.add_argument("q")
    sub.add_parser("stats", help="편별 통계")
    q = sub.add_parser("sql", help="SQL 직접 실행")
    q.add_argument("query")
    a = p.parse_args()

    if a.cmd == "build":
        DB.unlink(missing_ok=True)
        conn = notesdb.connect(DB)
        t = time.perf_counter()
        n = notesdb.load(conn)
        print(f"메모 {n}개를 {DB.name}에 넣었습니다 ({(time.perf_counter() - t) * 1000:.0f} ms, {DB.stat().st_size / 1024:.0f} KB)")
        return
    if not DB.exists():
        raise SystemExit("먼저 uv run main.py build 를 실행하세요")
    conn = notesdb.connect(DB)
    t = time.perf_counter()
    if a.cmd == "search":
        rows = (notesdb.search_like if a.like else notesdb.search_fts)(conn, a.q)
    elif a.cmd == "similar":
        rows = notesdb.search_vector(conn, a.q)
    elif a.cmd == "stats":
        rows = notesdb.stats(conn)
    else:
        rows = conn.execute(a.query).fetchall()
    dt = (time.perf_counter() - t) * 1000
    for r in rows:
        print("  ".join(str(x) for x in tuple(r)))
    print(f"({len(rows)}행 · {dt:.1f} ms)")


if __name__ == "__main__":
    main()
