"""지어낸 과제들: 같은 입력(32차원)에서 서로 다른 규칙으로 4가지 중 하나를 맞히기.
모든 과제는 공통 숨은 특징 48개를 쓰지만, 과제마다 주로 쓰는 특징이 다릅니다."""
import torch

D_IN, D_FEAT, N_CLS = 32, 48, 4


class World:
    def __init__(self, n_tasks=4, seed=0):
        g = torch.Generator().manual_seed(seed); self.n_tasks = n_tasks
        self.W = torch.randn(D_IN, D_FEAT, generator=g) / D_IN ** .5; self.b = torch.randn(D_FEAT, generator=g) * .5
        self.V = []
        for t in range(n_tasks):                                     # 과제마다 특징 16개를 주로 씀 (일부는 겹침)
            mask = torch.zeros(D_FEAT); mask[(torch.arange(16) + 10 * t) % D_FEAT] = 1
            self.V.append(torch.randn(D_FEAT, N_CLS, generator=g) * (mask[:, None] * 2 + .15))

    def feat(self, x):
        return torch.tanh(2 * (x @ self.W + self.b))

    def sample(self, task, n, seed=0):
        g = torch.Generator().manual_seed(seed * 100 + task + 1); x = torch.randn(n, D_IN, generator=g)
        return x, (self.feat(x) @ self.V[task]).argmax(1)

    def pretrain_data(self, n, seed=0):
        """사전 학습용: 숨은 특징 앞쪽 절반(24개)의 부호를 맞히는 일반 과제 (과제들의 바탕이 되지만 전부는 아님)."""
        g = torch.Generator().manual_seed(seed + 999); x = torch.randn(n, D_IN, generator=g)
        return x, (self.feat(x)[:, :D_FEAT // 2] > 0).float()
