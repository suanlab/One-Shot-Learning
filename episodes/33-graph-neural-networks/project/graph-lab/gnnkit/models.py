"""PyTorch만으로 만든 그래프 신경망: GCN · GraphSAGE · GAT · GIN과 노드 · 그래프 · 링크 모델."""
import torch
from torch import nn
import torch.nn.functional as F


def scatter_sum(src, index, n):
    out = torch.zeros(n, src.shape[-1], dtype=src.dtype)
    return out.index_add_(0, index, src)


def scatter_mean(src, index, n):
    s = scatter_sum(src, index, n)
    c = torch.zeros(n).index_add_(0, index, torch.ones(len(index))).clamp(min=1)
    return s / c[:, None]


class GCNConv(nn.Module):
    """H' = Â H W  (Â = D^-1/2 (A + I) D^-1/2, 희소 행렬 곱)."""
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, h, A_hat):
        return torch.sparse.mm(A_hat, self.lin(h))


class SAGEConv(nn.Module):
    """h' = W_self h + W_nb · mean(이웃 h)."""
    def __init__(self, d_in, d_out):
        super().__init__()
        self.self_lin, self.nb_lin = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out, bias=False)

    def forward(self, h, ei, n_dst=None):
        n_dst = n_dst or h.shape[0]
        nb = scatter_mean(h[ei[0]], ei[1], n_dst)
        return self.self_lin(h[:n_dst]) + self.nb_lin(nb)


class GATConv(nn.Module):
    """이웃마다 어텐션 점수 a^T [W h_i ‖ W h_j] → softmax 가중 합 (헤드 여러 개)."""
    def __init__(self, d_in, d_out, heads=4, concat=True, drop=.4):
        super().__init__()
        self.h, self.d, self.concat = heads, d_out, concat
        self.lin = nn.Linear(d_in, heads * d_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, d_out) * .1)
        self.a_dst = nn.Parameter(torch.randn(heads, d_out) * .1)
        self.drop = drop
        self.alpha = None

    def forward(self, h, ei):
        n = h.shape[0]
        z = self.lin(h).view(n, self.h, self.d)
        src, dst = ei
        e = F.leaky_relu((z[src] * self.a_src).sum(-1) + (z[dst] * self.a_dst).sum(-1), .2)   # (E, heads)
        e = e - e.max()
        w = e.exp()
        den = torch.zeros(n, self.h).index_add_(0, dst, w)
        alpha = w / den[dst].clamp(min=1e-16)
        self.alpha = alpha.detach()
        alpha = F.dropout(alpha, self.drop, self.training)
        out = torch.zeros(n, self.h, self.d).index_add_(0, dst, alpha[..., None] * z[src])
        return out.reshape(n, -1) if self.concat else out.mean(1)


class GINConv(nn.Module):
    """h' = MLP((1 + ε) h + Σ 이웃 h)  (합으로 모아 구조를 구별)."""
    def __init__(self, d_in, d_out):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Linear(d_out, d_out))

    def forward(self, h, ei):
        return self.mlp((1 + self.eps) * h + scatter_sum(h[ei[0]], ei[1], h.shape[0]))


class MLP(nn.Module):
    def __init__(self, d_in, d_h, k, drop=.5):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, d_h), nn.ReLU(), nn.Dropout(drop), nn.Linear(d_h, k))

    def forward(self, x, *_):
        return self.net(x)


class GCN(nn.Module):
    def __init__(self, d_in, d_h, k, layers=2, drop=.5, residual=False):
        super().__init__()
        dims = [d_in] + [d_h] * (layers - 1) + [k]
        self.convs = nn.ModuleList(GCNConv(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.drop, self.residual = drop, residual

    def forward(self, x, A_hat, return_hidden=False):
        h = x
        for i, conv in enumerate(self.convs):
            h_in = h
            h = conv(F.dropout(h, self.drop, self.training), A_hat)
            if i < len(self.convs) - 1:
                h = F.relu(h)
                if self.residual and h_in.shape == h.shape:
                    h = h + h_in
                hid = h
        return (h, hid) if return_hidden else h


class SAGE(nn.Module):
    def __init__(self, d_in, d_h, k, drop=.5):
        super().__init__()
        self.c1, self.c2, self.drop = SAGEConv(d_in, d_h), SAGEConv(d_h, k), drop

    def forward(self, x, ei, blocks=None):
        if blocks is None:                       # 전체 그래프
            h = F.relu(self.c1(F.dropout(x, self.drop, self.training), ei))
            return self.c2(F.dropout(h, self.drop, self.training), ei)
        (ei1, n1), (ei2, n2) = blocks            # 미니배치: 2홉 → 1홉 → 목표 노드
        h = F.relu(self.c1(F.dropout(x, self.drop, self.training), ei1, n1))
        return self.c2(F.dropout(h, self.drop, self.training), ei2, n2)


class GAT(nn.Module):
    def __init__(self, d_in, d_h, k, heads=8, drop=.6):
        super().__init__()
        self.c1 = GATConv(d_in, d_h, heads, True, drop)
        self.c2 = GATConv(d_h * heads, k, 1, False, drop)
        self.drop = drop

    def forward(self, x, ei):
        h = F.elu(self.c1(F.dropout(x, self.drop, self.training), ei))
        return self.c2(F.dropout(h, self.drop, self.training), ei)


class GraphClassifier(nn.Module):
    """원자 임베딩 → GIN(또는 GCN 평균) 몇 층 → 그래프마다 모으기(readout) → 분류."""
    def __init__(self, n_types=4, d=32, layers=3, kind="gin", pool="sum"):
        super().__init__()
        self.emb = nn.Embedding(n_types, d)
        self.kind, self.pool = kind, pool
        self.convs = nn.ModuleList((GINConv(d, d) if kind == "gin" else SAGEConv(d, d)) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(d * (layers + 1), d), nn.ReLU(), nn.Linear(d, 2))

    def forward(self, atoms, ei, batch, n_graphs):
        h = self.emb(atoms)
        hs = [h]
        for conv in self.convs:
            h = F.relu(conv(h, ei)) if self.kind == "gin" else F.relu(conv(h, ei))
            hs.append(h)
        agg = scatter_sum if self.pool == "sum" else scatter_mean
        g = torch.cat([agg(x, batch, n_graphs) for x in hs], 1)
        return self.head(g)


class GAE(nn.Module):
    """그래프 오토인코더: GCN 인코더로 노드 벡터, 두 벡터의 내적으로 「연결될 확률」."""
    def __init__(self, d_in, d_h=64, d_z=32):
        super().__init__()
        self.c1, self.c2 = GCNConv(d_in, d_h), GCNConv(d_h, d_z)

    def encode(self, x, A_hat):
        return self.c2(F.relu(self.c1(x, A_hat)), A_hat)

    @staticmethod
    def decode(z, pairs):
        return (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(-1)
