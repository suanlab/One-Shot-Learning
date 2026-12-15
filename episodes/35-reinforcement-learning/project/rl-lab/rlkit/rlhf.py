"""RLHF 축소판: 답변 후보 중 하나를 고르는 「정책」을 사람의 쌍 비교 선호로 맞추기.

- 답변마다 특징 4개 (정확함 · 친절함 · 길이 · 아부). 사람의 숨은 선호 = 정확함 · 친절함은 좋고, 너무 길거나 아부는 싫음.
- 보상 모델: 쌍 비교(Bradley–Terry)로 학습.  정책: 보상 − β·KL(참조 정책)을 최대화.  DPO: 보상 모델 없이 바로.
"""
import numpy as np
import torch
import torch.nn.functional as F

FEATURES = ["정확함", "친절함", "길이", "아부"]
TRUE_W = np.array([2.0, 1.0, -0.6, -1.5])


def make_answers(n=40, seed=35):
    """답변 후보 n개의 특징 (평균 0 근처) — 참조 정책은 길고 아부하는 답에 조금 더 쏠려 있음 (사전 학습의 버릇).
    마지막 두 개는 「장황한 답」: 친절하고 아주 길지만 내용은 별로."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 4)).astype(np.float32)
    X[-2:] = [[0.2, 1.5, 4.5, 0.5], [0.0, 1.2, 4.0, 0.8]]       # 「장황한 답」 두 개: 친절하고 아주 길지만 내용은 별로
    ref_logits = (0.6 * X[:, 2] + 0.8 * X[:, 3]).astype(np.float32)
    return X, ref_logits


def human_prefs(X, n_pairs=400, noise=1.0, length_bias=1.2, seed=35):
    """사람에게 두 답을 보여 주고 더 좋은 쪽을 고르게 함 (잡음 섞인 Bradley–Terry).
    length_bias > 0이면 평가자가 긴 답에 끌리는 버릇까지 섞임 (실제 RLHF 데이터에서 자주 보이는 편향)."""
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(X), (2, n_pairs))
    keep = i != j; i, j = i[keep], j[keep]
    u = X @ TRUE_W + length_bias * X[:, 2]
    p = 1 / (1 + np.exp(-(u[i] - u[j]) / noise))
    win = rng.random(len(i)) < p
    return np.where(win, i, j), np.where(win, j, i)          # (고른 답, 버린 답)


def train_reward_model(X, chosen, rejected, epochs=300, lr=.05):
    Xt = torch.as_tensor(X); w = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(epochs):
        r = Xt @ w
        loss = -F.logsigmoid(r[chosen] - r[rejected]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach().numpy(), loss.item()


def kl_tuned_policy(reward, ref_logits, beta):
    """보상 − β·KL(π ‖ π_ref)의 최적해는 닫힌 식: π ∝ π_ref · exp(r / β)."""
    lg = ref_logits + reward / beta
    return np.exp(lg - lg.max()) / np.exp(lg - lg.max()).sum()


def train_policy_pg(reward, ref_logits, beta=.5, steps=1500, lr=.05, bs=64, seed=0):
    """PPO 대신 단순한 정책 경사로: 답을 뽑고 (보상 − β·log(π/π_ref))만큼 그 답의 확률을 올림."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.tensor(ref_logits, requires_grad=True)
    ref_lp = torch.log_softmax(torch.as_tensor(ref_logits), 0)
    R = torch.as_tensor(reward, dtype=torch.float32)
    opt = torch.optim.Adam([logits], lr=lr)
    hist = dict(reward=[], kl=[])
    for _ in range(steps):
        lp = torch.log_softmax(logits, 0)
        a = torch.multinomial(lp.exp().detach(), bs, replacement=True, generator=g)
        score = (R[a] - beta * (lp[a].detach() - ref_lp[a]))
        loss = -((score - score.mean()) * lp[a]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        p = lp.exp().detach()
        hist["reward"].append(float((p * R).sum())); hist["kl"].append(float((p * (lp.detach() - ref_lp)).sum()))
    return torch.softmax(logits.detach(), 0).numpy(), hist


def train_dpo(ref_logits, chosen, rejected, beta=.5, epochs=400, lr=.05):
    """DPO: 보상 모델 없이 선호 쌍으로 바로 — log σ(β[(log π/π_ref)(고른 답) − (log π/π_ref)(버린 답)])."""
    logits = torch.tensor(ref_logits, requires_grad=True)
    ref_lp = torch.log_softmax(torch.as_tensor(ref_logits), 0)
    opt = torch.optim.Adam([logits], lr=lr)
    for _ in range(epochs):
        lr_ = torch.log_softmax(logits, 0) - ref_lp
        loss = -F.logsigmoid(beta * (lr_[chosen] - lr_[rejected])).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return torch.softmax(logits.detach(), 0).numpy()
