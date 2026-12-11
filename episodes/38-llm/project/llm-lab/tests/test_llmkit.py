import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from world import make_world, corpus, facts, josa, polite, HOLD_SUMS, NUM
import llmkit as lk


def test_world_and_korean_particles():
    assert josa("가결", "은", "는") == "은" and josa("가서", "은", "는") == "는"
    w = make_world()
    f = facts(w)
    assert not any(f"{NUM[a]} 더하기 {NUM[b]}" in x for a, b in HOLD_SUMS for x in f)    # 뺀 셈은 사전 학습에 없음
    assert polite("가결은 물결시에 산다.") == "가결은 물결시에 삽니다."


def test_bpe_roundtrip_and_compression():
    docs = corpus(make_world(), 300)
    tok = lk.BPE().train(docs, 100)
    for d in docs[:20]:
        assert tok.decode(tok.encode(d)) == d
    chars = sum(len(d.replace(" ", "")) + len(d.split()) for d in docs)
    assert sum(len(tok.encode(d)) for d in docs) < chars / 2                    # 글자 수의 절반 아래로


def test_causal_mask_and_kv_cache():
    torch.manual_seed(0)
    m = lk.GPT(50, d=32, layers=2, heads=2, ctx=16).eval()
    x = torch.randint(4, 50, (1, 10))
    a = m(x)[0, :5]; y = x.clone(); y[0, 7] = 5
    assert torch.allclose(a, m(y)[0, :5], atol=1e-6)                          # 미래 토큰이 과거 예측에 영향 없음
    assert lk.generate(m, [1, 7, 9], 8, stop=-1) == lk.generate(m, [1, 7, 9], 8, stop=-1, cache=False)


def test_tiny_model_learns_and_decoding():
    torch.manual_seed(0)
    docs = ["가 나 다 라 마"] * 50
    tok = lk.BPE().train(docs, 0)
    m = lk.GPT(len(tok), d=32, layers=1, heads=2, ctx=8)
    h = lk.train(m, lk.pack(tok, docs, 7), steps=150, bs=16, lr=3e-3, warmup=10)
    assert h["loss"][-1] < .3
    assert tok.decode(lk.generate(m, tok.encode("가 나", bos=True), 2)) == "다"          # ▁ + 다
    p = torch.tensor([3.0, 1.0, 0.5, -2.0])
    assert lk.pick(p, 0) == 0
    g = torch.Generator().manual_seed(0)
    assert {lk.pick(p, 1.0, top_k=1, gen=g) for _ in range(20)} == {0}


def test_reward_model_learns_a_preference():
    import llmkit as lk
    tok = lk.BPE().train(["가나 다라 마바", "가나 사아 자차"], 20)
    lk.set_seed(0)
    g = lk.GPT(len(tok), d=32, layers=1, heads=2, ctx=24)
    rm = lk.RewardModel(g)
    triples = [("가나", "다라", "사아"), ("가나", "마바", "자차")] * 4
    h = lk.train_reward(rm, tok, triples, steps=40, lr=3e-3, bs=4)
    assert h["acc"][-1] == 1.0 and rm.reward(tok, "가나", "다라") > rm.reward(tok, "가나", "사아")
