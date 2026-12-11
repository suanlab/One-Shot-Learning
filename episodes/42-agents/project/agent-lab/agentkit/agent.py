"""에이전트: 작은 GPT가 「행동:」 한 줄을 쓰면 프로그램이 도구를 실행해 「관찰:」을 붙이고, 다시 모델에게 넘기는 반복 (ReAct)."""
import math
import time

import numpy as np
import torch

from world import CITIES, JOBS, FRUITS, HOBBIES, ALL_NAMES
from .tools import parse_action, TOOLS, KEY


class Chars:
    """글자 단위 + 사람 이름은 토큰 하나."""
    def __init__(self, names=ALL_NAMES):
        base = "0123456789[],:+- \n?.이가은는의과와을를질문행동관찰답조회계산삭제태어난해도시직업과일취미사는좋아하몇년에살누먼저나중같읍없음모름예니오오류다시시도기록지워줘완료거부쓸수없도구그사람전더면됩까났"
        texts = base + "".join(CITIES + JOBS + FRUITS + HOBBIES)
        self.names = set(names)
        self.itos = ["<pad>", "<s>", "</s>"] + sorted(set(texts)) + sorted(self.names)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, text, bos=False):
        ids, i = [1] if bos else [], 0
        while i < len(text):
            if text[i:i + 2] in self.names: ids.append(self.stoi[text[i:i + 2]]); i += 2
            else: ids.append(self.stoi.get(text[i], 0)); i += 1
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i > 2)

    def __len__(self):
        return len(self.itos)


def batchify(tok, items):
    """items: [[(글, 손실 여부)]] → (X, M) · 행동 줄만 손실."""
    seqs = []
    for parts in items:
        ids, mask = [1], [False]
        for t, m in parts:
            e = tok.encode(t); ids += e; mask += [m] * len(e)
        seqs.append((ids, mask))
    T = max(len(i) for i, _ in seqs)
    X = torch.zeros(len(items), T, dtype=torch.long); M = torch.zeros_like(X, dtype=torch.bool)
    for k, (i, m) in enumerate(seqs):
        X[k, :len(i)] = torch.tensor(i); M[k, :len(m)] = torch.tensor(m)
    return X, M


def train(model, tok, draw, steps=2000, bs=48, lr=2e-3, warmup=100, seed=0):
    """draw(rng) → 학습용 기록 하나 (매 걸음 새로)."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1)
    hist, run, t0 = dict(step=[], loss=[]), [], time.time()
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        X, M = batchify(tok, [draw(rng) for _ in range(bs)])
        loss = model.loss(X, M)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if s % 50 == 0: hist["step"].append(s); hist["loss"].append(float(np.mean(run))); run = []
    model.eval(); hist["seconds"] = time.time() - t0
    return hist


@torch.no_grad()
def next_line(model, tok, text, max_new=40):
    """text 다음에 올 한 줄(줄바꿈 전까지)을 그리디로."""
    ids = tok.encode(text, bos=True)[-model.ctx:]
    caches = [dict() for _ in model.blocks]
    out, x, pos = [], torch.tensor([ids]), 0
    nl = tok.stoi["\n"]
    for _ in range(max_new):
        if pos + x.shape[1] > model.ctx: break
        nxt = int(model(x, caches, start=pos)[0, -1].argmax())
        if nxt == nl: break
        out.append(nxt); pos += x.shape[1]; x = torch.tensor([[nxt]])
    return tok.decode(out)


def run(model, tok, q, tools, history="", nocalc=False, max_steps=8):
    """에이전트 반복: 행동 → 도구 실행 → 관찰 → … → 답. → dict(answer, steps, text, status)"""
    tools.question = q
    text = history + ("[계산 도구 없음] " if nocalc else "") + f"질문: {q}\n"
    steps = []
    for _ in range(max_steps):
        text += "행동:"
        act = next_line(model, tok, text).strip()
        text += f" {act}\n"
        name, arg = parse_action(act)
        if name is None:
            steps.append((act, None)); return dict(answer=None, steps=steps, text=text, status="형식 오류")
        if name == "답":
            steps.append((act, None)); return dict(answer=arg, steps=steps, text=text, status="답")
        obs = tools(name, arg)
        steps.append((act, obs)); text += f"관찰: {obs}\n"
    return dict(answer=None, steps=steps, text=text, status="걸음 초과")
