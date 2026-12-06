"""강의 노트 검색기

    uv run main.py                 # 대화형: 검색어를 입력, 「?앞글자」는 자동완성, 빈 줄이면 끝
    uv run main.py 포인터 스택      # 한 번만 검색
"""
import sys
import time

from minisearch import NoteSearch, load_notes


def show(engine, query, k=5):
    t = time.perf_counter()
    res = engine.search(query, k)
    ms = (time.perf_counter() - t) * 1000
    print(f"\n「{query}」 검색 결과 {len(res)}개 ({ms:.2f} ms)")
    for rank, (score, d) in enumerate(res, 1):
        print(f"  {rank}. [{d['ep']}] {d['title']}  (점수 {score})")
        print(f"     {d['text'][:70]}…")
    if not res:
        print("  찾지 못했습니다. 다른 낱말로 검색해 보세요.")


def main():
    docs = load_notes()
    t = time.perf_counter()
    engine = NoteSearch(docs)
    print(f"노트 {len(docs)}개 · 낱말 {len(engine.idx.index)}개 · 트라이 노드 {engine.trie.size}개 "
          f"({(time.perf_counter() - t) * 1000:.0f} ms에 색인)")
    if len(sys.argv) > 1:
        show(engine, " ".join(sys.argv[1:]))
        return
    print("검색어를 입력하세요. 「?앞글자」는 자동완성, 빈 줄이면 끝납니다.")
    while True:
        q = input("\n검색> ").strip()
        if not q:
            break
        if q.startswith("?"):
            print("  추천:", ", ".join(engine.suggest(q[1:], 8)) or "(없음)")
        else:
            show(engine, q)
    c = engine.cache
    print(f"캐시: 적중 {c.hits}번 · 실패 {c.misses}번")


if __name__ == "__main__":
    main()
