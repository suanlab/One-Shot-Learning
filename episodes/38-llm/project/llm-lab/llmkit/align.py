"""정렬: DPO(Direct Preference Optimization). 같은 질문의 두 답 중 사람이 고른 쪽의 확률을, 기준 모델보다 더 높이도록."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F


def answer_logp(model, tok, prompt, answer):
    """log p(답 | 질문): 답 토큰들의 로그 확률 합."""
    p, a = tok.encode(prompt, bos=True), tok.encode(answer, eos=True)
    ids = torch.tensor([p + a])
    logits = model(ids[:, :-1]).log_softmax(-1)[0]
    tgt = ids[0, 1:]
    lp = logits.gather(1, tgt[:, None])[:, 0]
    return lp[len(p) - 1:].sum()


def dpo(model, tok, triples, steps=200, beta=0.1, lr=5e-4, seed=0, nll=0.0):
    """triples: [(질문, 고른 답, 버린 답)]. 기준 모델은 학습 전 복사본으로 고정.
    nll > 0이면 고른 답의 음의 로그우도도 더해(RPO) 확률이 함께 내려가는 것을 막음. → 기록"""
    ref = copy.deepcopy(model).eval()
    for q in ref.parameters(): q.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    hist, t0 = dict(loss=[], margin=[]), time.time()
    with torch.no_grad():
        ref_lp = [(answer_logp(ref, tok, q, c), answer_logp(ref, tok, q, r)) for q, c, r in triples]
    for s in range(steps):
        model.train()
        idx = rng.choice(len(triples), min(8, len(triples)), replace=False)
        losses, margins = [], []
        for i in idx:
            q, c, r = triples[i]
            lc, lr_ = answer_logp(model, tok, q, c), answer_logp(model, tok, q, r)
            m = beta * ((lc - ref_lp[i][0]) - (lr_ - ref_lp[i][1]))
            losses.append(-F.logsigmoid(m) - nll * lc / max(1, len(tok.encode(c)))); margins.append(m.item())
        loss = torch.stack(losses).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        hist["loss"].append(loss.item()); hist["margin"].append(float(np.mean(margins)))
    model.eval()
    hist["seconds"] = time.time() - t0
    return hist
