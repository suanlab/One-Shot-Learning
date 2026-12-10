"""LoRA: 원래 가중치 W는 얼리고, 작은 두 행렬 B(d×r) · A(r×k)만 학습해 W + (α/r)·BA로 씀."""
import torch
from torch import nn

TARGETS = ("att.qkv", "att.out", "mlp.0", "mlp.2")                   # 블록 안의 선형 층 네 개


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=8):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / base.in_features ** .5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))      # B = 0 → 처음엔 원래 모델과 똑같음
        self.enabled = True

    def delta(self):
        return self.scale * self.B @ self.A                          # ΔW (d×k)

    def forward(self, x):
        y = self.base(x)
        return y + self.scale * (x @ self.A.T @ self.B.T) if self.enabled else y


def freeze(model):
    for p in model.parameters(): p.requires_grad_(False)
    return model


def add_lora(model, r=4, alpha=8, targets=TARGETS):
    """모든 가중치를 얼리고 블록의 선형 층을 LoRALinear로 감쌈 → LoRA 파라미터만 학습."""
    freeze(model)
    for blk in model.blocks:
        for name in targets:
            parent, attr = _parent(blk, name)
            setattr(parent, attr, LoRALinear(getattr(parent, attr), r, alpha))
    return model


def loras(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def set_enabled(model, on=True):
    for _, m in loras(model): m.enabled = on


def adapter(model):
    """어댑터만 꺼내기: LoRA의 A · B (작은 파일로 저장 · 교체)."""
    return {f"{n}.{k}": getattr(m, k).detach().clone() for n, m in loras(model) for k in ("A", "B")}


def load_adapter(model, state):
    for n, m in loras(model):
        m.A.data.copy_(state[f"{n}.A"]); m.B.data.copy_(state[f"{n}.B"])


@torch.no_grad()
def merge(model):
    """W ← W + (α/r)BA 로 합치고 LoRALinear를 원래 nn.Linear로 되돌림 → 추론 비용이 원래 모델과 같아짐."""
    for blk in model.blocks:
        for n, m in list(blk.named_modules()):
            if isinstance(m, LoRALinear):
                m.base.weight += m.delta()
                parent, attr = _parent(blk, n)
                setattr(parent, attr, m.base)
    return model


def _parent(root, dotted):
    *path, last = dotted.split(".")
    for p in path: root = getattr(root, p)
    return root, last
