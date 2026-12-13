"""mini-search: 토큰화 · 역색인 · 트라이 · LRU 캐시를 확인합니다."""
from minisearch import LRUCache, NoteSearch, Trie, load_notes, tokenize


def test_tokenize_strips_josa_and_stopwords():
    assert tokenize("파이썬에서는 리스트를") == ["파이썬", "리스트"]
    assert tokenize("The Git and GitHub") == ["git", "github"]


def test_search_finds_matching_note():
    docs = [{"id": 0, "title": "스택", "text": "접시 더미처럼 마지막에 넣은 것이 먼저 나온다"},
            {"id": 1, "title": "큐", "text": "줄 서기처럼 먼저 온 것이 먼저 나간다"}]
    s = NoteSearch(docs)
    assert s.search("접시")[0][1]["id"] == 0
    assert s.search("없는낱말") == []


def test_trie_suggests_frequent_first():
    t = Trie()
    for w, n in [("파이썬", 5), ("파이프", 2), ("판다스", 9)]:
        t.add(w, n)
    words = [x[0] if isinstance(x, tuple) else x for x in t.suggest("파이")]
    assert words[:2] == ["파이썬", "파이프"] and "판다스" not in words


def test_lru_evicts_oldest():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3


def test_real_notes_and_cache_hit():
    s = NoteSearch(load_notes())
    first = s.search("포인터")
    assert first and s.search("포인터") == first and s.cache.hits >= 1
