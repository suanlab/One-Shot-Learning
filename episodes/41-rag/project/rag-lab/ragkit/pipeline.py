"""RAG 한 줄로: 질문 → 검색(조각 k개) → 문장 번호를 붙여 읽는 모델에게 → 답 · 근거 · (선택) 근거 검증."""
from .chunk import split_sentences
from .reader import make_prompt, generate, parse
from .rerank import question_name


class RAG:
    def __init__(self, retriever, reader, tok, method="hybrid", k=1, reranker=None, verify=False):
        self.r, self.m, self.tok = retriever, reader, tok
        self.method, self.k, self.reranker, self.verify = method, k, reranker, verify

    def __call__(self, q):
        ids = self.r.search(q, self.k, self.method, reranker=self.reranker)
        sents = [s for i in ids for s in split_sentences(self.r.texts[i])]
        raw = generate(self.m, self.tok, make_prompt(q, sents))
        ans, cite = parse(raw)
        if self.verify and ans is not None:                          # 근거 검증: 인용한 문장에 질문의 이름과 답이 실제로 있나
            ok = cite is not None and 1 <= cite <= len(sents) and question_name(q) in sents[cite - 1] and ans in sents[cite - 1]
            if not ok: ans, cite = None, None
        return dict(answer=ans, cite=cite, raw=raw, contexts=sents, ids=ids)
