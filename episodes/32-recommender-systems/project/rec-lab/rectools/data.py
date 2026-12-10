"""분할과 행렬: 사용자마다 마지막 시청 1개를 평가로 (leave-last-out)."""
import numpy as np
import scipy.sparse as sp


def leave_last_out(df, n_val=1):
    """시간 순으로 사용자마다 마지막 1개 = 평가, 그 앞 1개 = 검증, 나머지 = 학습."""
    df = df.sort_values(["user", "t"])
    rank = df.groupby("user").cumcount(ascending=False)
    return df[rank > n_val], df[(rank >= 1) & (rank <= n_val)], df[rank == 0]


def to_matrix(df, n_users, n_items, value=None):
    v = np.ones(len(df)) if value is None else df[value].to_numpy(float)
    return sp.csr_matrix((v, (df["user"], df["item"])), shape=(n_users, n_items))


def seen_mask(df, n_users, n_items):
    m = np.zeros((n_users, n_items), bool)
    m[df["user"].to_numpy(), df["item"].to_numpy()] = True
    return m


def histories(df, n_users):
    """사용자마다 시청 순서대로 영화 목록."""
    h = [[] for _ in range(n_users)]
    for u, i in df.sort_values(["user", "t"])[["user", "item"]].itertuples(index=False):
        h[u].append(i)
    return h
