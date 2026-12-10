"""가상 영화 추천 데이터 (실제 서비스 데이터 아님).

영화: 장르(1 ~ 2개) · 숨은 취향 벡터 · 인기도(멱법칙) · 시리즈(1편 → 2편 → …).
사용자: 장르 취향 · 활동량(멱법칙) · 후하게 주는 정도.
시청 순서: 본 영화의 다음 편이 있으면 높은 확률로 이어서 보고, 아니면 취향 × 인기도로 고름.
"""
import numpy as np
import pandas as pd

GENRES = ["액션", "코미디", "로맨스", "공포", "SF", "애니메이션", "다큐", "스릴러"]


def make_movies(n_items=500, seed=32, dim=16):
    rng = np.random.default_rng(seed)
    G = len(GENRES)
    g1 = rng.integers(0, G, n_items)
    g2 = np.where(rng.random(n_items) < .35, rng.integers(0, G, n_items), g1)
    genre = np.zeros((n_items, G))
    genre[np.arange(n_items), g1] = 1
    genre[np.arange(n_items), g2] = 1
    hidden = rng.normal(0, .8, (n_items, dim - G))                      # 장르로는 안 보이는 취향 (분위기 · 감독 스타일 …)
    vec = np.c_[genre * .8, hidden]
    pop = rng.pareto(1.2, n_items) + 1                                  # 소수 흥행작 · 긴 꼬리
    quality = rng.normal(0, .5, n_items)
    # 시리즈: 영화를 1 ~ 4편짜리 묶음으로 (같은 장르)
    series = np.full(n_items, -1); nxt = np.full(n_items, -1)
    order = rng.permutation(n_items); i = 0; sid = 0
    while i < n_items:
        ln = int(rng.choice([1, 1, 1, 2, 3, 4]))
        part = order[i:i + ln]
        for a, b in zip(part[:-1], part[1:]):
            nxt[a] = b
            genre[b] = genre[a]; vec[b] = vec[a] + rng.normal(0, .2, dim)            # 다음 편은 분위기도 비슷
        series[part] = sid; sid += 1; i += ln
    titles = [f"영화 {k:03d} · {GENRES[int(np.argmax(genre[k]))]}" for k in range(n_items)]
    return pd.DataFrame({"item": np.arange(n_items), "title": titles, "genre1": g1, "genres": [list(np.flatnonzero(r)) for r in genre],
                         "pop": pop, "quality": quality, "series": series, "next": nxt}), vec, genre


def make_interactions(n_users=1000, n_items=500, seed=32, dim=16, sequel_p=.45):
    """사용자마다 시청 순서대로 (user, item, rating, t). 별점 1 ~ 5."""
    items, vec, genre = make_movies(n_items, seed, dim)
    rng = np.random.default_rng(seed + 1)
    G = len(GENRES)
    taste_g = rng.dirichlet(np.full(G, .4), n_users) * 3                 # 장르 취향 (몇 개 장르에 쏠림)
    taste = np.c_[taste_g, rng.normal(0, .8, (n_users, dim - G))]
    activity = np.clip((rng.pareto(1.3, n_users) + 1) * 18, 10, 200).astype(int)
    generous = rng.normal(0, .4, n_users)
    affinity = taste @ vec.T / 2                                          # (사용자, 영화)
    logpop = np.log(items["pop"].to_numpy())
    rows = []
    t_global = 0
    for u in range(n_users):
        seen, last = set(), None
        logits = affinity[u] * 3.0 + .6 * logpop
        for _ in range(min(activity[u], n_items - 10)):
            if last is not None and items.at[last, "next"] >= 0 and items.at[last, "next"] not in seen and rng.random() < sequel_p:
                i = int(items.at[last, "next"])
            else:
                lg = logits.copy(); lg[list(seen)] = -1e9
                p = np.exp(lg - lg.max()); p /= p.sum()
                i = int(rng.choice(n_items, p=p))
            r = 3 + 1.1 * affinity[u, i] + items.at[i, "quality"] + generous[u] + rng.normal(0, .6)
            rows.append((u, i, int(np.clip(np.round(r), 1, 5)), t_global + len(seen)))
            seen.add(i); last = i
        t_global += 1
    df = pd.DataFrame(rows, columns=["user", "item", "rating", "t"])
    return df, items, {"vec": vec, "genre": genre, "taste": taste, "affinity": affinity}
