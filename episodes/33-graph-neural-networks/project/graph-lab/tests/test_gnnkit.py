import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gnnkit as gk
from citation import make_citation, planetoid_split, make_molecules, has_nitro


def test_graph_basics():
    A = gk.adjacency([(0, 1), (1, 2), (2, 3)], 4)
    assert (A != A.T).nnz == 0 and A.sum() == 6
    assert list(gk.bfs(A, 0)) == [0, 1, 2, 3]
    S = gk.gcn_norm(A).toarray()
    assert np.allclose(S, S.T) and np.isclose(gk.pagerank(A).sum(), 1)


def test_message_passing_layers():
    A = gk.adjacency([(0, 1), (1, 2)], 3)
    ei = gk.edge_index(A)
    h = torch.eye(3)
    mean = gk.scatter_mean(h[ei[0]], ei[1], 3)
    assert torch.allclose(mean[1], torch.tensor([.5, 0, .5]))
    gat = gk.GATConv(3, 4, heads=2)
    out = gat(h, gk.edge_index(A, self_loops=True))
    assert out.shape == (3, 8)
    den = torch.zeros(3, 2).index_add_(0, gk.edge_index(A, self_loops=True)[1], gat.alpha)
    assert torch.allclose(den, torch.ones(3, 2))          # 받는 노드마다 어텐션 합 = 1


def test_gcn_beats_words_only():
    D = make_citation(n=500, seed=1)
    A = gk.adjacency(D["edges"], D["n"])
    tr, va, te = planetoid_split(D["y"], n_val=100, n_test=200, seed=1)
    x, y = torch.as_tensor(D["x"]), torch.as_tensor(D["y"])
    gk.set_seed(0); gcn = gk.GCN(x.shape[1], 32, D["k"])
    gk.train_node(gcn, (x, gk.to_torch(gk.gcn_norm(A))), D["y"], tr, va, epochs=100)
    gk.set_seed(0); mlp = gk.MLP(x.shape[1], 32, D["k"])
    gk.train_node(mlp, (x,), D["y"], tr, va, epochs=100)
    assert gk.accuracy(gk.predict(gcn, (x, gk.to_torch(gk.gcn_norm(A)))), y, te) > gk.accuracy(gk.predict(mlp, (x,)), y, te) + .1


def test_molecules_and_neighbor_sampling():
    G, y = make_molecules(40, seed=2)
    assert all(has_nitro(g) == l for g, l in zip(G, y))
    atoms, ei, batch, n = gk.collate(G[:3])
    assert n == 3 and ei.shape[0] == 2 and batch.max() == 2
    A = gk.adjacency(np.array([(i, i + 1) for i in range(30)]), 31)
    nodes, blocks = gk.sample_blocks(A, np.array([0, 10]), (2, 2), np.random.default_rng(0))
    assert list(nodes[:2]) == [0, 10] and blocks[-1][1] == 2
