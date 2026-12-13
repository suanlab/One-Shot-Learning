"""입자계: 평면 위 입자 N개의 에너지(회전 · 이동 · 순서를 바꿔도 같음)와 힘."""
import math
import torch


def energy(pos):
    """pos (B, N, 2) → 에너지 (B,). 짝마다 모스(Morse)형 퍼텐셜: 너무 가까우면 밀고, 적당하면 당김."""
    d = torch.cdist(pos, pos) + torch.eye(pos.shape[1])                # 자기 자신은 거리 1로 (아래에서 지움)
    e = (1 - torch.exp(-1.5 * (d - 1.0))) ** 2 - 1
    e = e * (1 - torch.eye(pos.shape[1]))
    return e.sum((1, 2)) / 2


def forces(pos):
    """힘 = −∂E/∂위치 (B, N, 2)."""
    p = pos.clone().requires_grad_(True); E = energy(p).sum()
    return -torch.autograd.grad(E, p)[0]


def make(n, N=5, seed=0, spread=1.1):
    """입자 N개 배치 n개 (겹치지 않게 대충 퍼뜨림)."""
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, N, 2, generator=g) * spread
    return pos, energy(pos)


def rotate(pos, theta):
    c, s = math.cos(theta), math.sin(theta); R = torch.tensor([[c, -s], [s, c]], dtype=pos.dtype)
    return pos @ R.T


def random_rotate(pos, seed=0):
    g = torch.Generator().manual_seed(seed); th = torch.rand(len(pos), generator=g) * 2 * math.pi
    c, s = th.cos(), th.sin(); R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)   # (B, 2, 2)
    return torch.einsum("bij,bnj->bni", R, pos)
