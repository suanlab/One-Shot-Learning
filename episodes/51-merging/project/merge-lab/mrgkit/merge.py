"""가중치 공간에서 모델 합치기: 평균 · 과제 산술 · TIES · DARE · 보간."""
import torch


def flat(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])


def load(m, vec):
    i = 0
    for p in m.parameters():
        n = p.numel(); p.data.copy_(vec[i:i + n].view_as(p)); i += n
    return m


def task_vector(base, ft):
    """과제 벡터 τ = θ_ft − θ_base."""
    return flat(ft) - flat(base)


def average(models):
    return torch.stack([flat(m) for m in models]).mean(0)


def arithmetic(base, taus, lam=1.0):
    """θ = θ_base + λ Σ τ (λ에 음수를 주면 빼기 · 잊기)."""
    return flat(base) + lam * torch.stack(taus).sum(0)


def ties(base, taus, lam=1.0, keep=0.2):
    """TIES: ① 크기 상위 keep만 남기고 ② 자리마다 부호를 다수결(크기 합)로 정해 ③ 같은 부호끼리만 평균."""
    T = torch.stack(taus); k = int(T.shape[1] * keep)
    thr = T.abs().kthvalue(T.shape[1] - k, dim=1, keepdim=True).values; T = T * (T.abs() > thr)
    sign = torch.sign(T.sum(0)); agree = (torch.sign(T) == sign) & (T != 0)
    merged = (T * agree).sum(0) / agree.sum(0).clamp(min=1)
    return flat(base) + lam * merged


def dare(base, taus, lam=1.0, drop=0.9, seed=0):
    """DARE: 과제 벡터의 원소를 확률 drop로 지우고 1/(1−drop)로 키운 뒤 더함."""
    g = torch.Generator().manual_seed(seed); out = []
    for t in taus:
        keep = (torch.rand(t.shape, generator=g) > drop).float(); out.append(t * keep / (1 - drop))
    return flat(base) + lam * torch.stack(out).sum(0)


def interpolate(a, b, alpha):
    return (1 - alpha) * flat(a) + alpha * flat(b)


def sign_conflict(taus, keep=0.2):
    """상위 keep 원소 기준, 둘 이상의 과제가 다른 부호로 바꾸려는 자리 비율."""
    T = torch.stack(taus); k = int(T.shape[1] * keep)
    thr = T.abs().kthvalue(T.shape[1] - k, dim=1, keepdim=True).values; T = torch.sign(T * (T.abs() > thr))
    active = (T != 0).sum(0) >= 2
    return float(((T > 0).any(0) & (T < 0).any(0) & active).sum() / active.sum().clamp(min=1))
