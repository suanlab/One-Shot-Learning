"""실습용 가상 그래프 데이터 (실제 데이터 아님).

- make_citation: 가상 논문 인용망. 분야 7개, 논문 1,400편, 인용은 대부분 같은 분야끼리(동질성),
  단어 특징은 분야별 단어 분포에서 몇 개만 뽑아 잡음이 많음 (Cora와 비슷한 모양).
- make_molecules: 가상 분자 그래프. 원자 4종(C · N · O · S), 「N이 O 두 개와 바로 붙은 무리(니트로기)」가
  있으면 독성 1. 원자 개수 분포는 두 부류가 같아서, 원자 개수만 세면 맞힐 수 없음.
"""
import numpy as np

FIELDS = ["비전", "언어", "강화 학습", "그래프", "음성", "추천", "이론"]
ATOMS = ["C", "N", "O", "S"]


def make_citation(n=1400, k=7, vocab=300, avg_deg=5.0, homophily=.65, words=10, boost=.8, seed=33):
    """가상 논문 인용망 → dict(edges (E, 2) 무방향 · 중복 없음, x (n, vocab) 0/1, y (n,), year (n,))."""
    rng = np.random.default_rng(seed)
    y = np.sort(rng.integers(0, k, n))
    rng.shuffle(y)
    w = (rng.pareto(2.2, n) + 1)                              # 인기 논문일수록 많이 인용됨
    m = int(n * avg_deg / 2)
    edges = set()
    by = [np.flatnonzero(y == c) for c in range(k)]
    pw = [w[b] / w[b].sum() for b in by]
    pall = w / w.sum()
    while len(edges) < m:
        a = rng.choice(n, p=pall)
        if rng.random() < homophily:
            b = rng.choice(by[y[a]], p=pw[y[a]])
        else:
            b = rng.choice(n, p=pall)
        if a != b:
            edges.add((min(a, b), max(a, b)))
    edges = np.array(sorted(edges))
    # 단어: 분야마다 자주 쓰는 단어 40개 + 모두가 쓰는 공통 단어
    topic = np.full((k, vocab), .2)
    for c in range(k):
        topic[c, rng.choice(vocab, 40, replace=False)] += boost
    topic /= topic.sum(1, keepdims=True)
    x = np.zeros((n, vocab), np.float32)
    for i in range(n):
        x[i, rng.choice(vocab, words, replace=False, p=topic[y[i]])] = 1
    year = rng.integers(2015, 2027, n)
    return dict(edges=edges, x=x, y=y, year=year, n=n, k=k)


def planetoid_split(y, per_class=20, n_val=300, n_test=600, seed=33):
    """분야마다 20편만 정답을 아는 학습 집합 · 검증 300편 · 평가 600편."""
    rng = np.random.default_rng(seed)
    tr = np.concatenate([rng.choice(np.flatnonzero(y == c), per_class, replace=False) for c in np.unique(y)])
    rest = rng.permutation(np.setdiff1d(np.arange(len(y)), tr))
    return np.sort(tr), np.sort(rest[:n_val]), np.sort(rest[n_val:n_val + n_test])


def _tree(rng, n):
    """무작위 나무 + 고리 몇 개 (분자 골격 흉내)."""
    e = [(i, int(rng.integers(0, i))) for i in range(1, n)]
    for _ in range(rng.integers(0, 3)):
        a, b = rng.choice(n, 2, replace=False)
        if (a, b) not in e and (b, a) not in e:
            e.append((int(a), int(b)))
    return e


def make_molecules(n_graphs=1000, seed=33):
    """가상 분자 그래프 목록 → list of dict(atoms (n,), edges (E, 2)), y (n_graphs,)."""
    rng = np.random.default_rng(seed)
    graphs, ys = [], []
    for g in range(n_graphs):
        label = g % 2
        n = int(rng.integers(10, 22))
        atoms = rng.choice([0, 1, 2, 3], n, p=[.7, .08, .14, .08])
        e = _tree(rng, n)
        # 두 부류 모두 N 하나 · O 두 개를 더함: 독성(1)은 N-O, N-O로 붙이고, 아니면 따로 흩어 붙임
        hosts = rng.choice(n, 3)
        N, O1, O2 = n, n + 1, n + 2
        atoms = np.concatenate([atoms, [1, 2, 2]])
        if label:
            e += [(int(hosts[0]), N), (N, O1), (N, O2)]
        else:
            e += [(int(hosts[0]), N), (int(hosts[1]), O1), (int(hosts[2]), O2)]
        # 우연히 생긴 니트로기 모양은 부류 0에서 지움 (원자 종류를 C로)
        edges = np.array(e)
        if not label:
            deg_o = {}
            for a, b in edges:
                for p, q in ((a, b), (b, a)):
                    if atoms[p] == 1 and atoms[q] == 2:
                        deg_o[p] = deg_o.get(p, 0) + 1
            for p, c in deg_o.items():
                if c >= 2:
                    atoms[p] = 0 if p != N else atoms[p]
        graphs.append(dict(atoms=atoms.astype(int), edges=edges))
        ys.append(label)
    return graphs, np.array(ys)


def has_nitro(g):
    """N이 O 두 개 이상과 바로 붙어 있나 (정답 규칙)."""
    a, e = g["atoms"], g["edges"]
    cnt = np.zeros(len(a), int)
    for p, q in e:
        if a[p] == 1 and a[q] == 2: cnt[p] += 1
        if a[q] == 1 and a[p] == 2: cnt[q] += 1
    return int(cnt.max() >= 2)
