"""llm-lab: 가상 세계의 글로 작은 GPT를 처음부터 (토크나이저 → 사전 학습 → 지시 따르기), CPU 1분 안팎.

    uv run main.py data                     # 가상 세계 요약과 사전 학습 문서 예시
    uv run main.py tokenize 가결은 물결시에 산다.   # BPE로 자른 토큰과 번호
    uv run main.py pretrain                 # 사전 학습 → out/base.pt (CPU 40초 안팎)
    uv run main.py sft                      # 사람 36명의 질문 · 답으로 지시 따르기 → out/sft.pt (20초 안팎)
    uv run main.py ask 카별은 어디에 사나요?     # 지시 따르기 모델에 질문 (카별은 지시 학습 때 못 본 사람)
    uv run main.py sample 가결은 0.8         # 사전 학습 모델로 이어 쓰기 (온도 0.8)
"""
import json
import sys
from pathlib import Path

import torch

from world import make_world, corpus, qa_pairs, prompt, polite, refuse, NAMES
import llmkit as lk

OUT = Path(__file__).parent / "out"
CFG = dict(d=96, layers=3, heads=4, ctx=48)
torch.set_num_threads(2)


def _world():
    w = make_world(); return w, corpus(w), qa_pairs(w)


def tokenizer(docs, qa):
    """사전 학습 문서 + 질문 · 답 글로 BPE 학습 (병합 300번)."""
    extra = [f"{prompt(q)} {a} {polite(a)}" for q, a in qa] + [refuse(n) for n in NAMES]
    return lk.BPE().train(docs + extra, 300)


def split_qa(qa):
    """지시 학습: 사람 36명 + 도시 · 셈 질문 / 시험: 나머지 12명 (사전 학습 글에서만 본 사람)."""
    first = lambda q: q.split()[0][:2]                                     # noqa: E731
    tr = [(q, a) for q, a in qa if first(q) in NAMES[:36] or first(q) not in NAMES]
    te = [(q, a) for q, a in qa if first(q) in NAMES[36:]]
    return tr, te


def data():
    w, docs, qa = _world()
    print(f"사람 {len(w['people'])}명 · 도시 {len(w['city_nation'])}곳 · 문서 {len(docs):,}개 · 질문 · 답 {len(qa)}개")
    for d in docs[:3]: print(" ·", d)
    return docs


def tokenize(*words):
    _, docs, qa = _world()
    tok = tokenizer(docs, qa)
    text = " ".join(words) or "가결은 물결시에 산다."
    print(f"낱말 사전 {len(tok)}개 → {tok.tokenize(text)} → {tok.encode(text)}")
    return tok


def _save(model, name, tok):
    OUT.mkdir(exist_ok=True)
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    (OUT / "tok.json").write_text(json.dumps(tok.state(), ensure_ascii=False))


def _load(name):
    tok = lk.BPE.load(json.loads((OUT / "tok.json").read_text()))
    m = lk.GPT(len(tok), **CFG); m.load_state_dict(torch.load(OUT / f"{name}.pt", weights_only=True))
    return m.eval(), tok


def pretrain(steps=1000):
    _, docs, qa = _world()
    tok = tokenizer(docs, qa)
    lk.set_seed(0)
    m = lk.GPT(len(tok), **CFG)
    h = lk.train(m, lk.pack(tok, docs, CFG["ctx"]), steps=int(steps), bs=32, lr=3e-3)
    _save(m, "base", tok)
    print(f"사전 학습 {int(steps)}걸음 · {h['seconds']:.0f}초 · 파라미터 {sum(p.numel() for p in m.parameters()):,}개 · 손실 {h['loss'][0]:.2f} → {h['loss'][-1]:.2f}")
    return m


def sft(steps=600):
    m, tok = _load("base")
    _, _, qa = _world()
    tr, te = split_qa(qa)
    X, M = lk.sft_batch(tok, [(prompt(q), a) for q, a in tr], 40)
    lk.set_seed(0)
    h = lk.train(m, X, steps=int(steps), bs=32, lr=1e-4, mask=M, warmup=20)
    _save(m, "sft", tok)
    acc = sum(_answer(m, tok, q) == a for q, a in te) / len(te)
    print(f"지시 따르기 {int(steps)}걸음 · {h['seconds']:.0f}초 · 못 본 사람 12명 질문 {len(te)}개 정답률 {acc:.0%}")
    return m


def _answer(m, tok, q, **kw):
    return tok.decode(lk.generate(m, tok.encode(prompt(q), bos=True), 24, **kw))


def ask(*words):
    m, tok = _load("sft")
    q = " ".join(words) or "카별은 어디에 사나요?"
    a = _answer(m, tok, q)
    print(f"질문: {q}\n답: {a}")
    return a


def sample(start="가결은", temperature=0.8, n=3):
    m, tok = _load("base")
    for s in range(int(n)):
        print(f"[{s + 1}]", start, tok.decode(lk.generate(m, tok.encode(start, bos=True), 30, temperature=float(temperature), seed=s)))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["data"]
    {"data": data, "tokenize": tokenize, "pretrain": pretrain, "sft": sft, "ask": ask, "sample": sample}[cmd](*args)
