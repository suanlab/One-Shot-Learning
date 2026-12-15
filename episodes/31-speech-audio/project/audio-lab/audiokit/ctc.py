"""CTC: 글자 사전 · 그리디 디코딩 · 글자 오류율(CER) · 학습 루프."""
import time

import numpy as np
import torch
from torch import nn

VOCAB = ["_", "아", "이", "우", "에", "오"]          # 0번은 CTC 빈칸


def encode(text):
    return [VOCAB.index(c) for c in text]


def greedy_decode(logp):
    """프레임마다 가장 큰 토큰 → 연속 중복 합치기 → 빈칸 지우기."""
    best = logp.argmax(-1).tolist()
    out, prev = [], None
    for k in best:
        if k != prev and k != 0:
            out.append(VOCAB[k])
        prev = k
    return "".join(out)


def _edit(a, b):
    d = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return int(d[-1])


def cer(refs, hyps):
    """글자 오류율 = 편집 거리 합 / 정답 글자 수."""
    return sum(_edit(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r) for r in refs))


def _pad(feats):
    T = max(f.shape[1] for f in feats)
    return torch.stack([torch.nn.functional.pad(torch.tensor(f), (0, T - f.shape[1])) for f in feats])


def fit_ctc(model, feats, texts, *, epochs=20, batch_size=32, lr=2e-3, seed=31):
    """feats: 정규화한 로그 Mel 목록 (Mel, T), texts: 모음 문자열 목록."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(feats) + batch_size - 1) // batch_size))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    hist, t0 = [], time.perf_counter()
    for ep in range(epochs):
        model.train(); tot = 0.0
        for idx in torch.randperm(len(feats), generator=g).split(batch_size):
            x = _pad([feats[i] for i in idx])
            tgt = [torch.tensor(encode(texts[i])) for i in idx]
            logp = model(x)
            loss = ctc(logp.transpose(0, 1), torch.cat(tgt), torch.full((len(idx),), logp.shape[1]),
                       torch.tensor([len(t) for t in tgt]))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        hist.append(tot / len(feats))
    return {"loss": hist, "seconds": time.perf_counter() - t0}


def transcribe(model, feats):
    model.eval()
    with torch.no_grad():
        return [greedy_decode(model(torch.tensor(f)[None])[0]) for f in feats]
