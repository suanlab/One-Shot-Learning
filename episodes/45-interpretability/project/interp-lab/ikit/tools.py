"""해석 도구: 기여도 · 캐시 · logit lens · probe · 인과 추적 · 헤드 끄기 · 희소 오토인코더 · steering · 모델 편집(ROME 축소판)."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def _ids(tok, prompt): return torch.tensor([tok.encode(prompt, bos=True)])


@torch.no_grad()
def answer_dist(model, tok, prompts, **kw):
    """프롬프트들 → 마지막 자리 다음 낱말 확률 (N, V)."""
    return torch.cat([model(_ids(tok, p), **kw)[0, -1:].softmax(-1) for p in prompts])


def accuracy(model, tok, items, **kw):
    """items: [(프롬프트, 정답 낱말)] → 정답률."""
    P = answer_dist(model, tok, [p for p, _ in items], **kw)
    return float(np.mean([tok.itos[int(P[i].argmax())] == a for i, (_, a) in enumerate(items)]))


# ---------------------------------------------------------------- 입력 기여도
def grad_x_input(model, tok, prompt, target):
    """정답 로짓의 기울기 · 입력 임베딩 → 토큰마다 점수."""
    ids = _ids(tok, prompt)
    x = model.embed(ids).detach().requires_grad_(True)
    model(x=x)[0, -1, tok.stoi[target]].backward()
    return (x.grad * x).sum(-1)[0].detach().numpy()


def integrated_gradients(model, tok, prompt, target, steps=32):
    """기준점(토큰 임베딩 0, 위치만)에서 실제 입력까지 기울기를 적분 × (입력 − 기준)."""
    ids = _ids(tok, prompt)
    x1 = model.embed(ids).detach(); x0 = model.pos(torch.arange(ids.shape[1]))[None].detach()
    total = torch.zeros_like(x1)
    for a in torch.linspace(0, 1, steps):
        x = (x0 + a * (x1 - x0)).requires_grad_(True)
        model(x=x)[0, -1, tok.stoi[target]].backward()
        total += x.grad
    return ((total / steps) * (x1 - x0)).sum(-1)[0].numpy()


# ---------------------------------------------------------------- 캐시 · logit lens · probe
@torch.no_grad()
def run_with_cache(model, tok, prompts):
    """같은 길이 프롬프트 여러 개 → (logits, cache)"""
    ids = torch.cat([_ids(tok, p) for p in prompts]); c = {}
    return model(ids, cache=c), c


@torch.no_grad()
def logit_lens(model, tok, prompts, target_words):
    """층마다 잔차(마지막 자리)를 바로 출력층에 통과시켜 정답 확률 · 1등 정답률. → (probs (L+1,), top1 (L+1,))"""
    _, c = run_with_cache(model, tok, prompts)
    tgt = torch.tensor([tok.stoi[w] for w in target_words])
    probs, top1 = [], []
    for r in c["resid"]:
        p = model.head(model.ln(r[:, -1])).softmax(-1)
        probs.append(float(p[torch.arange(len(tgt)), tgt].mean())); top1.append(float((p.argmax(-1) == tgt).float().mean()))
    return np.array(probs), np.array(top1)


def train_probe(Xtr, ytr, Xte, yte, n_cls, epochs=300, lr=.05, wd=1e-3):
    """linear probe (로지스틱 회귀). → 시험 정답률"""
    Xtr, Xte = torch.as_tensor(Xtr).float(), torch.as_tensor(Xte).float()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    lin = nn.Linear(Xtr.shape[1], n_cls); opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    ytr_t = torch.as_tensor(ytr)
    for _ in range(epochs):
        loss = F.cross_entropy(lin(Xtr), ytr_t); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return float((lin(Xte).argmax(-1).numpy() == np.asarray(yte)).mean())


# ---------------------------------------------------------------- 인과 추적 (Meng et al., 2022)
@torch.no_grad()
def causal_trace(model, tok, prompt, target, subj_pos, noise=3.0, n=10, kind="resid", seed=0):
    """주어 자리 임베딩에 잡음을 넣어 망가뜨린 뒤, (층, 자리) 하나씩 깨끗한 값으로 되돌려 정답 확률이 얼마나 회복되나.
    kind: resid(블록 입력 잔차) · mlp · att(그 블록의 MLP · 어텐션 출력만 되돌림. 어텐션은 같은 블록 MLP 앞에서). → (깨끗, 망가짐, 표 (층, 자리))"""
    ids = _ids(tok, prompt); t = tok.stoi[target]; T = ids.shape[1]
    clean = {}; p_clean = float(model(ids, cache=clean)[0, -1].softmax(-1)[t])
    std = float(model.tok.weight.std()) * noise
    g = torch.Generator().manual_seed(seed)
    noises = [torch.randn(1, len(subj_pos), model.tok.weight.shape[1], generator=g) * std for _ in range(n)]

    def corrupt(l, x, z):
        if l == 0: x = x.clone(); x[:, subj_pos] += z
        return x

    def run(extra=None):
        ps = []
        for z in noises:
            cc = {}
            def ed(l, x, z=z, cc=cc):
                x = corrupt(l, x, z)
                return extra(l, x, cc) if extra else x
            ps.append(float(model(ids, edit=ed, cache=cc)[0, -1].softmax(-1)[t]))
        return float(np.mean(ps))
    p_bad = run()
    L = model.L
    out = np.zeros((L, T))
    for l in range(L):
        for p in range(T):
            if kind == "resid":
                def ex(ll, x, cc, l=l, p=p):
                    if ll == l: x = x.clone(); x[:, p] = clean["resid"][l][:, p]
                    return x
                out[l, p] = run(ex)
            elif kind == "mlp":
                def ex(ll, x, cc, l=l, p=p):
                    if ll == l + 1:                      # 블록 l이 끝난 뒤: MLP 출력만 망가진 값 → 깨끗한 값으로 바꿔 더함
                        x = x.clone(); x[:, p] += clean["mlp"][l][:, p] - cc["mlp"][l][:, p]
                    return x
                out[l, p] = run(ex)
            else:                                        # att: 어텐션 출력을 같은 블록의 MLP에 들어가기 전에 깨끗한 값으로 바꿈
                ca = clean["resid"][l + 1][:, p] - clean["resid"][l][:, p] - clean["mlp"][l][:, p]
                def hook(mod, inp, res, ca=ca, p=p):
                    a, att = res; a = a.clone(); a[:, p] = ca
                    return a, att
                h = model.blocks[l].att.register_forward_hook(hook)
                try: out[l, p] = run()
                finally: h.remove()
    return p_clean, p_bad, out


def head_ablation(model, tok, items):
    """헤드 하나씩 끄고 정답률이 얼마나 떨어지나 → (층, 헤드) 표."""
    base = accuracy(model, tok, items)
    return base, np.array([[base - accuracy(model, tok, items, head_mask={(l, h): 0.})
                            for h in range(model.H)] for l in range(model.L)])


# ---------------------------------------------------------------- 희소 오토인코더
class SAE(nn.Module):
    """d차원 활성화 → m개(m ≫ d)의 희소 특징 → 다시 d차원. 손실 = 복원 + λ · L1."""
    def __init__(self, d, m):
        super().__init__()
        self.enc, self.dec = nn.Linear(d, m), nn.Linear(m, d)
        with torch.no_grad(): self.dec.weight /= self.dec.weight.norm(dim=0, keepdim=True)

    def forward(self, x):
        f = F.relu(self.enc(x - self.dec.bias)); return self.dec(f), f


def train_sae(acts, m=256, l1=3e-3, epochs=60, bs=256, lr=3e-3, seed=0):
    """활성화는 평균 길이가 √d가 되도록 맞춘 뒤 학습 (λ를 층 · 모델과 상관없이 쓰려고). → (sae, scale, 통계)"""
    torch.manual_seed(seed)
    acts = torch.as_tensor(acts).float()
    scale = float(acts.shape[1] ** .5 / acts.norm(dim=1).mean()); acts = acts * scale
    sae = SAE(acts.shape[1], m)
    opt = torch.optim.Adam(sae.parameters(), lr=lr); g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(len(acts), generator=g).split(bs):
            r, f = sae(acts[b])
            loss = ((r - acts[b]) ** 2).sum(-1).mean() + l1 * f.abs().sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): sae.dec.weight /= sae.dec.weight.norm(dim=0, keepdim=True)
    with torch.no_grad():
        r, f = sae(acts)
        fvu = float(((r - acts) ** 2).sum() / ((acts - acts.mean(0)) ** 2).sum())
    return sae, scale, dict(fvu=fvu, l0=float((f > 0).float().sum(-1).mean()), dead=float(((f > 0).sum(0) == 0).float().mean()))


# ---------------------------------------------------------------- steering
def steer_answer(model, tok, prompts, vec, layer, alpha, pos=None):
    """층 layer 입력 잔차에 alpha · vec을 더함 (pos가 None이면 모든 자리). → 확률 (N, V)"""
    v = torch.as_tensor(vec).float()
    def ed(l, x):
        if l == layer:
            x = x.clone()
            if pos is None: x += alpha * v
            else: x[:, pos] += alpha * v
        return x
    return answer_dist(model, tok, prompts, edit=ed)


# ---------------------------------------------------------------- 모델 편집 (ROME 축소판)
@torch.no_grad()
def _keys(model, tok, prompts, layer, pos):
    _, c = run_with_cache(model, tok, prompts)
    return c["hid"][layer][:, pos]                                   # MLP 안쪽 활성화 (= proj의 입력)


def rome_edit(model, tok, layer, prompt, subj_pos, new_target, cov_prompts, steps=60, lr=.5, l2=1e-2):
    """「주어 → 새 답」을 MLP 한 층(proj)의 랭크 1 수정으로 심음.
    ① 키 k = 주어 마지막 자리의 MLP 안쪽 활성화 ② 그 자리 MLP 출력을 v로 바꿨을 때 새 답 확률이 최대가 되는 v* 찾기
    ③ W ← W + (v* − W k)(C⁻¹k)ᵀ / (kᵀ C⁻¹ k)  (C: 여러 주어의 키 공분산 — 다른 키는 덜 건드림)"""
    W = model.blocks[layer].proj.weight                              # (d, 4d)
    for p_ in model.parameters(): p_.requires_grad_(False)
    k = _keys(model, tok, [prompt], layer, subj_pos)[0]
    K = _keys(model, tok, cov_prompts, layer, subj_pos)
    C = K.T @ K / len(K) + 1e-2 * torch.eye(K.shape[1])
    ids = _ids(tok, prompt); t = tok.stoi[new_target]
    c0 = {}; model(ids, cache=c0); m0 = c0["mlp"][layer][0, subj_pos].clone()
    delta = torch.zeros_like(m0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            def ed(l, x):
                if l == layer + 1: x = x.clone(); x[:, subj_pos] = x[:, subj_pos] + delta
                return x
            loss = -model(ids, edit=ed)[0, -1].log_softmax(-1)[t] + l2 * (delta ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    v_star = m0 + delta.detach() - model.blocks[layer].proj.bias
    ck = torch.linalg.solve(C, k)
    with torch.no_grad(): W += torch.outer(v_star - W @ k, ck) / (k @ ck)
    for p_ in model.parameters(): p_.requires_grad_(True)
    return float(delta.detach().norm())
