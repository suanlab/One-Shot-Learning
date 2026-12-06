"""강의 노트 검색기 — 오늘 배운 자료구조로 만든 작은 검색 엔진

- 역색인 (해시 테이블): 단어 → 그 단어가 나오는 노트 번호들(set)
- 트라이: 앞 글자로 단어 자동완성
- 힙: 점수가 높은 노트 k개만 고르기 (heapq.nlargest)
- LRU 캐시: 최근 검색 결과를 기억 (해시 테이블 + 이중 연결 리스트 = OrderedDict)
"""
import heapq
import json
import math
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

# 한국어 낱말 끝에 붙는 조사 (긴 것부터 떼어 봅니다)
JOSA = sorted("은 는 이 가 을 를 의 에 로 으로 와 과 도 만 인 란 이란 에서 에게 까지 부터 보다 처럼 이나 나 이고 하고 이다 입니다 합니다 하는 하면 해서 했습니다".split(),
              key=len, reverse=True)
STOP = {"것", "수", "등", "때", "더", "및", "이", "그", "저", "한", "두", "the", "a", "an", "of", "to", "in", "is", "and"}


def tokenize(text):
    """글을 낱말 목록으로 자릅니다. 한글은 끝의 조사를 떼고, 영어는 소문자로 바꿉니다."""
    words = []
    for w in re.findall(r"[가-힣]+|[A-Za-z][A-Za-z0-9+#]*|\d+", text):
        w = w.lower()
        if re.match(r"[가-힣]", w):
            if w in JOSA:                   # 「Git으로」의 「으로」처럼 조사만 남은 조각은 버림
                continue
            for _ in range(2):              # 「파이썬에서는」처럼 두 개까지 뗍니다
                for j in JOSA:
                    if w.endswith(j) and len(w) - len(j) >= 2:
                        w = w[: -len(j)]
                        break
        if w not in STOP and (len(w) >= 2 or w.isdigit()):
            words.append(w)
    return words


class InvertedIndex:
    """역색인: 단어마다 그 단어가 나오는 노트 번호를 해시 테이블(dict)에 담습니다."""

    def __init__(self, docs):
        self.docs = docs
        self.index = defaultdict(set)      # 단어 → {노트 번호, ...}
        self.tf = []                        # 노트마다 낱말 수 세기 (Counter)
        for d in docs:
            words = tokenize(d["title"] + " " + d["title"] + " " + d["text"])   # 제목은 두 번 세어 더 중요하게
            self.tf.append(Counter(words))
            for w in words:
                self.index[w].add(d["id"])

    def idf(self, w):
        """드물게 나오는 단어일수록 큰 값 (모든 노트에 나오면 거의 0)"""
        return math.log(len(self.docs) / (1 + len(self.index.get(w, ()))) + 1)

    def search(self, query, k=5):
        words = tokenize(query)
        if not words:
            return []
        sets = [self.index.get(w, set()) for w in words]
        hits = set.intersection(*sets)            # 모든 단어가 나오는 노트 (AND)
        if not hits:
            hits = set.union(*sets)               # 없으면 하나라도 나오는 노트 (OR)
        score = lambda i: sum(self.tf[i][w] * self.idf(w) for w in words)
        top = heapq.nlargest(k, hits, key=score)  # 힙으로 상위 k개만
        return [(round(score(i), 2), self.docs[i]) for i in top]


class TrieNode:
    __slots__ = ("kids", "count")

    def __init__(self):
        self.kids = {}     # 다음 글자 → 자식 노드
        self.count = 0     # 이 노드에서 끝나는 단어가 몇 번 나왔나


class Trie:
    """트라이: 글자 하나가 노드 하나. 같은 앞부분을 나눠 씁니다."""

    def __init__(self):
        self.root = TrieNode()
        self.size = 0

    def add(self, word, n=1):
        node = self.root
        for ch in word:
            if ch not in node.kids:
                node.kids[ch] = TrieNode()
                self.size += 1
            node = node.kids[ch]
        node.count += n

    def suggest(self, prefix, k=5):
        node = self.root
        for ch in prefix:                     # 1) 앞 글자를 따라 내려가고
            if ch not in node.kids:
                return []
            node = node.kids[ch]
        found = []
        stack = [(node, prefix)]              # 2) 그 아래 단어를 모두 모은 뒤 (스택으로 DFS)
        while stack:
            nd, w = stack.pop()
            if nd.count:
                found.append((nd.count, w))
            for ch, kid in nd.kids.items():
                stack.append((kid, w + ch))
        return [w for _, w in heapq.nlargest(k, found)]   # 3) 많이 나온 k개


class LRUCache:
    """가장 오래 안 쓴 것부터 버리는 캐시. OrderedDict = 해시 테이블 + 이중 연결 리스트"""

    def __init__(self, capacity=32):
        self.capacity = capacity
        self.data = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key):
        if key not in self.data:
            self.misses += 1
            return None
        self.hits += 1
        self.data.move_to_end(key)            # 방금 썼으니 맨 뒤(가장 최근)로
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)     # 맨 앞(가장 오래된 것)을 버림


class NoteSearch:
    """검색 · 자동완성 · 캐시를 한데 묶은 검색기"""

    def __init__(self, docs, cache_size=32):
        self.idx = InvertedIndex(docs)
        self.trie = Trie()
        for w, ids in self.idx.index.items():
            self.trie.add(w, sum(self.idx.tf[i][w] for i in ids))
        self.cache = LRUCache(cache_size)

    def search(self, query, k=5):
        key = (query.strip().lower(), k)
        res = self.cache.get(key)
        if res is None:
            res = self.idx.search(query, k)
            self.cache.put(key, res)
        return res

    def suggest(self, prefix, k=5):
        return self.trie.suggest(prefix.strip().lower(), k)


def load_notes(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent / "data" / "notes.json"
    return json.loads(path.read_text(encoding="utf-8"))
