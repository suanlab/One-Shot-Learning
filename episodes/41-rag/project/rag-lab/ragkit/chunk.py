"""문서 나누기: 문장 단위 · 문장 여러 개 묶기(겹침 포함) · 글자 수로 자르기."""
import re


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]


def by_sentences(text, size=1, overlap=0):
    """문장 size개씩 묶고, 다음 덩어리와 overlap개 문장을 겹침."""
    s = split_sentences(text)
    step = max(1, size - overlap)
    return [" ".join(s[i:i + size]) for i in range(0, max(1, len(s) - overlap), step) if s[i:i + size]]


def by_chars(text, size=40, overlap=0):
    """문장을 무시하고 글자 수로 자름 (문장이 중간에 잘릴 수 있음)."""
    step = max(1, size - overlap)
    return [text[i:i + size] for i in range(0, len(text), step) if text[i:i + size].strip()]


def chunk_corpus(docs, how="sent", size=1, overlap=0):
    """→ [{"id", "doc", "text"}] (doc: 어느 문서에서 왔는지)"""
    out = []
    for d in docs:
        parts = by_sentences(d["text"], size, overlap) if how == "sent" else by_chars(d["text"], size, overlap)
        for t in parts: out.append(dict(id=len(out), doc=d["id"], text=t))
    return out
