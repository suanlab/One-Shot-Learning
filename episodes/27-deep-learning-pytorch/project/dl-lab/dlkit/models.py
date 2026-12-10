"""신경망 두 개: 손글씨 숫자를 분류하는 MLP, 중고차 값을 맞히는 임베딩 + MLP."""
import torch
from torch import nn


class MLP(nn.Module):
    """입력 → [선형 → (배치 정규화) → ReLU → 드롭아웃] × 층 수 → 출력"""

    def __init__(self, n_in: int, hidden=(128, 64), n_out: int = 10, dropout: float = .2, batchnorm: bool = True):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h)]
            if batchnorm:
                layers += [nn.BatchNorm1d(h)]
            layers += [nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, n_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CarNet(nn.Module):
    """범주마다 임베딩(번호 → 작은 벡터) + 숫자 특성 → MLP → log 가격 하나"""

    def __init__(self, n_num: int, cardinalities, emb_dim: int = 4, hidden=(128, 64), dropout: float = .1):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n, min(emb_dim, (n + 1) // 2)) for n in cardinalities])
        d = n_num + sum(e.embedding_dim for e in self.embs)
        self.mlp = MLP(d, hidden, n_out=1, dropout=dropout, batchnorm=True)

    def forward(self, x_num, x_cat):
        e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        return self.mlp(torch.cat([x_num, *e], dim=1)).squeeze(1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
