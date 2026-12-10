import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from world import make_people, documents, questions, josa, ALL_NAMES
import ragkit as rk


def test_world_and_josa():
    assert josa("가결", "은는") == "가결은" and josa("자온", "이가") == "자온이" and josa("교사", "으로로") == "교사로"
    P = make_people(); D = documents(P)
    assert len(D) == 130 and all(len(d["sents"]) == 5 for d in D)
    q = questions(P[:1])[0]
    assert q["answer"] in D[0]["text"]


def test_chunking():
    t = "가 나. 다 라. 마 바."
    assert rk.by_sentences(t, 1) == ["가 나.", "다 라.", "마 바."]
    assert rk.by_sentences(t, 2, 1) == ["가 나. 다 라.", "다 라. 마 바."]
    assert "".join(rk.by_chars(t, 4)) == t


def test_bm25_and_rrf():
    b = rk.BM25(["자온은 안개시에 산다.", "카슬은 물결시에 산다.", "자온의 직업은 농부다."])
    assert b.search("카슬은 어디에 사나요?", 1)[0][0] == 1
    assert rk.rrf([[0, 1, 2], [1, 0, 2]])[:2] in ([0, 1], [1, 0]) and rk.rrf([[2, 0], [2, 1]])[0] == 2


def test_tokenizer_names_and_reader_format():
    tok = rk.Chars(rk.vocab_texts(make_people()), ALL_NAMES)
    ids = tok.encode("가결은 물결시에 산다.")
    assert tok.itos[ids[0]] == "가결" and tok.decode(ids) == "가결은 물결시에 산다."
    assert rk.parse("안개시 [2]") == ("안개시", 2) and rk.parse("모름") == (None, None)
    m = rk.GPT(len(tok), d=32, layers=1, heads=2, ctx=160)
    X, M = rk.reader.batchify(tok, rk.sampler()(np.random.default_rng(0), 4))
    assert M.any() and float(m.loss(X, M)) > 0
