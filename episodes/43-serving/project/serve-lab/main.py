"""serve-lab: 작은 GPT로 LLM 서빙 기법을 직접 재 보는 실험실 (CPU).

    uv run main.py train                   # 큰 모델(4층) · 초안 모델(1층)을 가상 세계 글로 학습 → out/ (CPU 3분 남짓)
    uv run main.py bench                   # 캐시 없음 vs KV 캐시 · 배치 · int8 · 투기적 디코딩 속도
    uv run main.py write "가결은 "          # 이어 쓰기
"""
import sys
from pathlib import Path

import numpy as np
import torch

import servekit as sk

OUT = Path(__file__).parent / "out"
BIG = dict(d=256, layers=4, heads=8, ctx=320)
SMALL = dict(d=64, layers=1, heads=2, ctx=320)
torch.set_num_threads(2)
TEXT = sk.corpus()
TOK = sk.Chars(TEXT)


def train(steps=400):
    data = TOK.encode(TEXT)
    for name, cfg in [("big", BIG), ("small", SMALL)]:
        torch.manual_seed(0)
        m = sk.GPT(len(TOK), **cfg)
        h = sk.train(m, data, steps=int(steps))
        OUT.mkdir(exist_ok=True); torch.save(m.state_dict(), OUT / f"{name}.pt")
        print(f"{name}: 파라미터 {sum(p.numel() for p in m.parameters()):,}개 · {h['seconds']:.0f}초 · 손실 {np.mean(h['loss'][:20]):.2f} → {np.mean(h['loss'][-20:]):.2f}")


def load(name="big"):
    m = sk.GPT(len(TOK), **(BIG if name == "big" else SMALL))
    m.load_state_dict(torch.load(OUT / f"{name}.pt", weights_only=True))
    return m.eval()


def write(prompt="가결은 ", n=80):
    m = load()
    out, t = sk.generate(m, TOK.encode(prompt), int(n))
    print(prompt + TOK.decode(out)); print(f"첫 토큰 {t['ttft'] * 1000:.1f}ms · 토큰당 {t['tpot'] * 1000:.1f}ms")


def bench(n=100):
    big, small = load("big"), load("small")
    p = TOK.encode("가결은 물결시에 산다. 가결의 직업은 ")
    r = {}
    r["캐시 없음"] = sk.generate(big, p, n, cache=False)[1]["total"]
    r["KV 캐시"] = sk.generate(big, p, n)[1]["total"]
    r["int8"] = sk.generate(sk.int8(load("big")), p, n)[1]["total"]
    r["투기적 디코딩"] = sk.speculative(big, small, p, n)[1]["total"]
    _, tb = sk.generate_batch(big, [p] * 8, n); r["배치 8 (요청당)"] = tb / 8
    for k, v in r.items(): print(f"{k:12s} {n / v:7.0f} 토큰/초")
    return r


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["bench"]
    {"train": train, "bench": bench, "write": write}[cmd](*args)
