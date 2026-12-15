"""rag-lab: 지어낸 사람 130명의 문서로 검색(BM25 · 벡터 · 하이브리드) + 작은 GPT 읽는 모델을 묶은 RAG 실험실 (CPU 수 분).

    uv run main.py build                       # 임베딩 모델 · 읽는 모델 학습 → out/
    uv run main.py search "타빈의 거주지는?"      # 세 검색기의 1등 조각 비교
    uv run main.py ask "타빈의 거주지는?"         # 검색 → 읽기 → 답 · 근거
    uv run main.py eval                        # 시험용 40명 질문으로 검색 · 답 정답률
"""
import sys
from pathlib import Path

import numpy as np
import torch

from world import make_people, documents, questions, sentence, N_TRAIN, ALL_NAMES
import ragkit as rk

OUT = Path(__file__).parent / "out"
CFG = dict(d=96, layers=3, heads=4, ctx=160)
torch.set_num_threads(2)
PEOPLE = make_people()
DOCS = documents(PEOPLE)
TRAIN = [p for p in PEOPLE if p["id"] < N_TRAIN]
TEST = [p for p in PEOPLE if p["id"] >= N_TRAIN]


def tokenizer():
    return rk.Chars(rk.vocab_texts(PEOPLE), ALL_NAMES)


def build(steps=1500):
    """임베딩 모델: 학습용 90명의 (질문, 정답 문장)으로 대조 학습 · 읽는 모델: 지어낸 사람의 문서를 읽고 답하기."""
    torch.manual_seed(0)
    enc = rk.Encoder()
    pairs = [(q["q"], sentence(PEOPLE[q["person"]], q["attr"])) for q in questions(TRAIN)]
    he = rk.train_encoder(enc, pairs)
    tok = tokenizer()
    torch.manual_seed(0)
    m = rk.GPT(len(tok), **CFG)
    hr = rk.train(m, tok, rk.sampler(), steps=int(steps))
    OUT.mkdir(exist_ok=True)
    torch.save(enc.state_dict(), OUT / "encoder.pt"); torch.save(m.state_dict(), OUT / "reader.pt")
    print(f"임베딩 모델 {he['seconds']:.0f}초 · 읽는 모델 {int(steps)}걸음 {hr['seconds']:.0f}초 · 손실 {hr['loss'][0]:.2f} → {hr['loss'][-1]:.4f}")
    return enc, m


def load(chunk="doc"):
    """→ (검색기, 읽는 모델, tokenizer) · chunk: doc(사람 문서 하나) · sent(문장 하나)"""
    enc = rk.Encoder(); enc.load_state_dict(torch.load(OUT / "encoder.pt", weights_only=True)); enc.eval()
    tok = tokenizer()
    m = rk.GPT(len(tok), **CFG); m.load_state_dict(torch.load(OUT / "reader.pt", weights_only=True)); m.eval()
    chunks = rk.chunk_corpus(DOCS, "sent", 5 if chunk == "doc" else 1)
    return rk.Retriever(chunks, enc), m, tok


def search(q="타빈의 거주지는?"):
    retr, _, _ = load("sent")
    for meth in ["bm25", "dense", "hybrid"]:
        print(f"{meth:6s} → " + " | ".join(retr.texts[i] for i in retr.search(q, 3, meth)))


def ask(q="타빈의 거주지는?", method="hybrid"):
    retr, m, tok = load()
    r = rk.RAG(retr, m, tok, method)(q)
    print(f"{q} → {r['raw']}   (근거: {r['contexts'][r['cite'] - 1] if r['cite'] else '없음'})")
    return r


def eval(method="hybrid"):
    retr, m, tok = load()
    rag = rk.RAG(retr, m, tok, method)
    qs = questions(TEST)
    ok = [rag(q["q"])["answer"] == q["answer"] for q in qs]
    print(f"{method}: 시험용 {len(qs)}문제 정답률 {np.mean(ok):.0%}")
    return float(np.mean(ok))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["ask"]
    {"build": build, "search": search, "ask": ask, "eval": eval}[cmd](*args)
