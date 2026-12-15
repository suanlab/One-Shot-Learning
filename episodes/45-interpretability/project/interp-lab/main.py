"""interp-lab: 가상 세계 사실을 외운 작은 GPT를 열어 보기 (CPU 1분 안팎 학습).

    uv run main.py train                 # 학습 → out/model.pt
    uv run main.py ask 가 윤 의 도시 는      # 다음 낱말 상위 5개
    uv run main.py lens 가 윤 의 도시 는     # 층마다 logit lens
    uv run main.py trace 가 윤 의 도시 는    # 인과 추적 표 (층 × 자리)
"""
import sys
from pathlib import Path

import numpy as np
import torch

from world import make_world, corpus, Tok, NAMES, prompt, ATTRS
import ikit as ik

OUT = Path(__file__).parent / "out"
CFG = dict(d=64, layers=4, heads=4, ctx=32)
TOK = Tok(); W = make_world()
torch.set_num_threads(2)


def train(steps=3000):
    ik.set_seed(0); m = ik.GPT(len(TOK), **CFG)
    h = ik.train(m, ik.pack(TOK, corpus(W), CFG["ctx"]), steps=steps)
    OUT.mkdir(exist_ok=True); torch.save(m.state_dict(), OUT / "model.pt")
    return m, h


def load():
    m = ik.GPT(len(TOK), **CFG); m.load_state_dict(torch.load(OUT / "model.pt", weights_only=True)); return m.eval()


def items(attr="도시", names=NAMES):
    key = ATTRS[attr][0] if attr in ATTRS else None
    from world import CITY_NATION
    return [(prompt(n, attr), W[n][key] if key else CITY_NATION[W[n]["city"]]) for n in names]


if __name__ == "__main__":
    cmd, rest = sys.argv[1], " ".join(sys.argv[2:])
    if cmd == "train":
        m, h = train(); print(f"{h['seconds']:.0f}초 · 마지막 손실 {h['loss'][-1]:.3f}")
        for a in list(ATTRS) + ["나라"]: print(a, f"{ik.accuracy(m, TOK, items(a)):.0%}")
    else:
        m = load()
        if cmd == "ask":
            p = ik.answer_dist(m, TOK, [rest])[0]; top = p.topk(5)
            print(" · ".join(f"{TOK.itos[i]} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
        elif cmd == "lens":
            _, c = ik.run_with_cache(m, TOK, [rest])
            for l, r in enumerate(c["resid"]):
                p = m.head(m.ln(r[0, -1])).softmax(-1); i = int(p.argmax()); print(l, TOK.itos[i], f"{p[i]:.2f}")
        elif cmd == "trace":
            p = ik.answer_dist(m, TOK, [rest])[0]; tgt = TOK.itos[int(p.argmax())]
            pc, pb, tab = ik.causal_trace(m, TOK, rest, tgt, [1, 2], noise=10)
            print(f"정답 {tgt} · 깨끗 {pc:.2f} · 망가짐 {pb:.2f}"); print(np.round(tab, 2))
