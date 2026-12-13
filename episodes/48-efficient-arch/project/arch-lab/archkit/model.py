"""한 가지 틀(정규화 → 토큰 믹서 → 잔차 → MLP 또는 MoE)에 토큰 믹서만 바꿔 끼우는 언어 모델."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attn(nn.Module):
    """소프트맥스 어텐션 (window가 있으면 앞쪽 window개만 보는 지역 어텐션). kv_heads < heads면 GQA."""
    def __init__(self, d, heads=4, window=None, kv_heads=None):
        super().__init__(); self.h, self.kh, self.w = heads, kv_heads or heads, window; self.dk = d // heads
        self.q = nn.Linear(d, d); self.kv = nn.Linear(d, 2 * self.kh * self.dk); self.o = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape; q = self.q(x).view(B, T, self.h, self.dk).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.kh, self.dk).permute(2, 0, 3, 1, 4)
        if self.kh != self.h: k, v = k.repeat_interleave(self.h // self.kh, 1), v.repeat_interleave(self.h // self.kh, 1)
        i = torch.arange(T); m = i[None] <= i[:, None]
        if self.w: m = m & (i[:, None] - i[None] < self.w)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class LinearAttn(nn.Module):
    """선형 어텐션: softmax(QKᵀ)V 대신 φ(Q)(φ(K)ᵀV) — 누적합으로 길이에 비례하는 비용."""
    def __init__(self, d, heads=4):
        super().__init__(); self.h, self.dk = heads, d // heads; self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape; q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).unbind(2)
        q, k = F.elu(q) + 1, F.elu(k) + 1
        kv = torch.einsum("bthd,bthe->bthde", k, v).cumsum(1)          # 지금까지의 φ(k)vᵀ 합 = 상태
        z = k.cumsum(1)
        y = torch.einsum("bthd,bthde->bthe", q, kv) / (torch.einsum("bthd,bthd->bth", q, z)[..., None] + 1e-6)
        return self.o(y.reshape(B, T, D))


def scan(a, b):
    """h_t = a_t ⊙ h_{t-1} + b_t 를 앞에서부터 차례로 (상태 크기는 길이와 무관)."""
    h = torch.zeros_like(b[:, 0]); out = []
    for t in range(b.shape[1]): h = a[:, t] * h + b[:, t]; out.append(h)
    return torch.stack(out, 1)


class SSM(nn.Module):
    """대각 선형 상태 공간: h_t = Ā h_{t-1} + B̄ x_t,  y_t = C h_t. selective=True면 Δ · B · C가 입력에 따라 바뀜 (Mamba)."""
    def __init__(self, d, state=16, selective=False):
        super().__init__(); self.sel, self.N = selective, state
        self.inp = nn.Linear(d, 2 * d); self.conv = nn.Conv1d(d, d, 4, padding=3, groups=d)
        self.A = nn.Parameter(-torch.exp(torch.log(torch.arange(1, state + 1).float()).repeat(d, 1)))   # (d, N) 음수
        if selective: self.xp = nn.Linear(d, 2 * state); self.dtp = nn.Linear(d, d)   # B · C, 채널별 Δ를 입력에서
        else: self.B = nn.Parameter(torch.randn(d, state) * .5); self.C = nn.Parameter(torch.randn(d, state) * .5); self.dt = nn.Parameter(torch.zeros(d))
        self.D = nn.Parameter(torch.ones(d)); self.o = nn.Linear(d, d)

    def forward(self, x):
        B_, T, D = x.shape; u, g = self.inp(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        if self.sel:
            p = self.xp(u); dt = F.softplus(self.dtp(u) - 4); Bm, Cm = p[..., :self.N], p[..., self.N:]
            a = torch.exp(dt[..., None] * self.A)                     # (B,T,D,N)
            b = (dt[..., None] * Bm[:, :, None, :]) * u[..., None]
            h = scan(a, b); y = (h * Cm[:, :, None, :]).sum(-1)
        else:
            dt = F.softplus(self.dt - 4); a = torch.exp(dt[:, None] * self.A).expand(B_, T, D, self.N)
            b = (dt[:, None] * self.B) * u[..., None]
            h = scan(a, b); y = (h * self.C).sum(-1)
        return self.o((y + self.D * u) * F.silu(g))


class MLP(nn.Module):
    def __init__(self, d, mult=4): super().__init__(); self.a = nn.Linear(d, mult * d); self.b = nn.Linear(mult * d, d)
    def forward(self, x): return self.b(F.gelu(self.a(x)))


class MoE(nn.Module):
    """전문가 혼합: 토큰마다 라우터가 전문가 top-k개를 골라 그 출력만 섞음. aux = 부하 균형 손실."""
    def __init__(self, d, experts=6, k=1, mult=2):
        super().__init__(); self.k = k; self.router = nn.Linear(d, experts); self.ex = nn.ModuleList([MLP(d, mult) for _ in range(experts)])
        self.aux = torch.tensor(0.); self.last = None

    def forward(self, x):
        sh = x.shape; x = x.reshape(-1, sh[-1]); p = self.router(x).softmax(-1)
        w, idx = p.topk(self.k, -1); w = w / w.sum(-1, keepdim=True); y = torch.zeros_like(x)
        for e, ex in enumerate(self.ex):
            m = (idx == e)
            r = m.any(-1)
            if r.any(): y[r] += (w * m).sum(-1)[r, None] * ex(x[r])
        frac = F.one_hot(idx[:, 0], len(self.ex)).float().mean(0); self.aux = len(self.ex) * (frac * p.mean(0)).sum()
        self.last = idx[:, 0].view(sh[:-1])
        return y.view(sh)


MIXERS = {"어텐션": lambda d: Attn(d), "지역 어텐션": lambda d: Attn(d, window=8), "선형 어텐션": lambda d: LinearAttn(d),
          "SSM": lambda d: SSM(d), "선택적 SSM": lambda d: SSM(d, selective=True)}


class Net(nn.Module):
    """layers: 토큰 믹서 이름 목록 (예: ["선택적 SSM", "어텐션"]) · moe=True면 MLP 대신 전문가 혼합."""
    def __init__(self, layers, d=64, vocab=128, ctx=256, moe=False, experts=6, mult=4):
        super().__init__(); self.emb = nn.Embedding(vocab, d); self.pos = nn.Embedding(ctx, d)
        self.mix = nn.ModuleList([MIXERS[k](d) if isinstance(k, str) else k for k in layers])
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in layers]); self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in layers])
        self.ff = nn.ModuleList([MoE(d, experts) if moe else MLP(d, mult) for _ in layers])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab); self.names = [k if isinstance(k, str) else type(k).__name__ for k in layers]

    def forward(self, ids):
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1]))
        for m, n1, n2, f in zip(self.mix, self.n1, self.n2, self.ff): x = x + m(n1(x)); x = x + f(n2(x))
        return self.head(self.ln(x))

    def aux(self): return sum(f.aux for f in self.ff if isinstance(f, MoE))
