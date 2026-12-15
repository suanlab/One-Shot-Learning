"""읽는 모델: 찾은 문서(문장 번호를 붙여)와 질문을 받아 답과 근거 문장 번호를 쓰는 작은 GPT.

    질문: 자온의 거주지는? [1] 자온의 직업은 농부다. [2] 자온은 안개시에 산다. 답: → 「안개시 [2];」
    물은 사실이 문서에 없으면 → 「모름;」 · 문서 없이(닫힌 책) → 「질문: … 답:」 만으로 학습한 모델과 비교
"""
import math
import time

import numpy as np
import torch

from world import ATTRS, CITIES, JOBS, FRUITS, HOBBIES, random_person
from world.data import sentence, Q, josa


class Chars:
    """글자 단위 tokenizer + 사람 이름은 통째로 토큰 하나 (BPE가 자주 나오는 낱말을 한 토큰으로 묶는 것과 같은 효과)."""
    def __init__(self, texts, names=()):
        extra = "0123456789[]: ;.?!모름질문답"
        self.names = set(names)
        self.itos = ["<pad>", "<s>", "</s>"] + sorted(set("".join(texts) + extra)) + sorted(self.names)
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


def vocab_texts(people):
    t = [sentence(p, a, s) for p in people for a in ATTRS for s in (0, 1)]
    t += [q for qs in Q.values() for q in qs] + CITIES + JOBS + FRUITS + HOBBIES + [josa("가", x) for x in ("은는", "이가")]
    return t


def make_prompt(q, contexts=None):
    if contexts is None: return f"질문: {q} 답:"
    return f"질문: {q} " + " ".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts)) + " 답:"      # 질문을 먼저: 읽으면서 찾게


def target(value, pos=None):
    return " 모름;" if pos is None else f" {value} [{pos}];"


def sampler(people=None, qs=None, closed=False, p_none=.15):
    """학습용 예를 뽑는 함수 (매 걸음 새로).
    기본: 한 사람의 문서(문장 1 ~ 5개, 순서 섞음)를 보고 답 + 근거 문장 번호 · 물은 사실이 문서에 없으면 「모름」.
    people이 None이면 매번 지어낸 사람으로 (특정 사람을 외우지 않고 「읽는 법」만 배움).
    closed=True면 문서 없이 질문 → 답 (닫힌 책: people의 사실을 외움)."""
    by_id = {p["id"]: p for p in people} if people else {}

    def person(rng):
        if people: q = qs[rng.integers(len(qs))]; return by_id[q["person"]], q
        p = random_person(rng)
        a = ATTRS[rng.integers(5)]
        t = Q[a][rng.integers(len(Q[a]))]
        q = t.replace("{n}{은}", josa(p["name"], "은는")).replace("{n}{이}", josa(p["name"], "이가")).replace("{n}", p["name"])
        return p, dict(q=q, answer=p[a], attr=a)

    def draw(rng, n):
        out = []
        for _ in range(n):
            p, q = person(rng)
            if closed:
                out.append((make_prompt(q["q"]), f" {q['answer']};")); continue
            others = [a for a in ATTRS if a != q["attr"]]
            k = int(rng.integers(0, 5))
            ctx_attrs = [others[i] for i in rng.choice(4, k, replace=False)]
            none = rng.random() < p_none and k > 0
            if not none: ctx_attrs.insert(int(rng.integers(0, k + 1)), q["attr"])
            ctx = [sentence(p, a) for a in ctx_attrs]
            out.append((make_prompt(q["q"], ctx), target(None) if none else target(q["answer"], ctx_attrs.index(q["attr"]) + 1)))
        return out
    return draw


def batchify(tok, items):
    seqs = [(tok.encode(p, bos=True), tok.encode(a)) for p, a in items]
    T = max(len(p) + len(a) for p, a in seqs)
    X = torch.zeros(len(items), T, dtype=torch.long); M = torch.zeros_like(X, dtype=torch.bool)
    for i, (p, a) in enumerate(seqs):
        X[i, :len(p) + len(a)] = torch.tensor(p + a); M[i, len(p):len(p) + len(a)] = True
    return X, M


def train(model, tok, draw, steps=3000, bs=48, lr=2e-3, warmup=100, seed=0, log_every=50):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1)
    hist, run, t0 = dict(step=[], loss=[]), [], time.time()
    for s in range(1, steps + 1):
        model.train()
        f = min(1, s / warmup) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))
        for g in opt.param_groups: g["lr"] = lr * max(f, .05)
        X, M = batchify(tok, draw(rng, bs))
        loss = model.loss(X, M)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if s % log_every == 0: hist["step"].append(s); hist["loss"].append(float(np.mean(run))); run = []
    model.eval(); hist["seconds"] = time.time() - t0
    return hist


@torch.no_grad()
def generate(model, tok, prompt, max_new=16):
    ids = tok.encode(prompt, bos=True)[-model.ctx:]
    caches = [dict() for _ in model.blocks]
    out, x, pos = [], torch.tensor([ids]), 0
    for _ in range(max_new):
        if pos + x.shape[1] > model.ctx: break
        nxt = int(model(x, caches, start=pos)[0, -1].argmax())
        if nxt == tok.stoi[";"]: break
        out.append(nxt); pos += x.shape[1]; x = torch.tensor([[nxt]])
    return tok.decode(out).strip()


def parse(text):
    """「안개시 [1]」 → ("안개시", 1) · 「모름」 → (None, None)"""
    if text.startswith("모름"): return None, None
    if "[" in text:
        a, b = text.rsplit("[", 1)
        try: return a.strip(), int(b.strip(" ]"))
        except ValueError: return a.strip(), None
    return text.strip(), None
