"""agent-lab: 조회 · 계산 · 삭제 도구를 쓰는 작은 GPT 에이전트 실험실 (CPU 5분 남짓 학습).

    uv run main.py train                              # 모범 기록으로 에이전트 학습 → out/agent.pt
    uv run main.py ask "타빈과 차담의 나이를 더하면?"     # 행동 · 관찰 기록과 답
    uv run main.py eval                               # 시험용 40명으로 과제별 성공률
"""
import sys
from pathlib import Path

import numpy as np
import torch

from world import make_people, N_TRAIN
import agentkit as ak

OUT = Path(__file__).parent / "out"
CFG = dict(d=96, layers=3, heads=4, ctx=160)
torch.set_num_threads(2)
PEOPLE = make_people()
TEST = [p for p in PEOPLE if p["id"] >= N_TRAIN]


def train(steps=2000):
    """지어낸 사람으로 만든 모범 기록(과제 다섯 · 삭제 · 일시 오류 · 없는 사람 · 기억 · 계산 없음)을 매 걸음 새로 뽑아 학습."""
    tok = ak.Chars()
    torch.manual_seed(0)
    m = ak.GPT(len(tok), **CFG)
    h = ak.train(m, tok, ak.sample, steps=int(steps))
    OUT.mkdir(exist_ok=True); torch.save(m.state_dict(), OUT / "agent.pt")
    print(f"{int(steps)}걸음 · {h['seconds']:.0f}초 · 파라미터 {sum(p.numel() for p in m.parameters()):,}개 · 손실 {h['loss'][0]:.2f} → {h['loss'][-1]:.4f}")
    return m


def load():
    tok = ak.Chars()
    m = ak.GPT(len(tok), **CFG); m.load_state_dict(torch.load(OUT / "agent.pt", weights_only=True))
    return m.eval(), tok


def pairs(n=40):
    """시험용 사람 짝 (태어난 해가 다르게)."""
    out = []
    for i in range(n):
        a, b = TEST[i % len(TEST)], TEST[(i + 5) % len(TEST)]
        if a["year"] == b["year"]: b = TEST[(i + 6) % len(TEST)]
        out.append((a, b))
    return out


def ask(q="타빈과 차담의 나이를 더하면?"):
    m, tok = load()
    r = ak.run(m, tok, q, ak.Tools(PEOPLE))
    print(r["text"].rstrip()); print(f"→ {r['status']}: {r['answer']}")
    return r


def eval():
    m, tok = load()
    res = {}
    for task in ak.TASKS:
        ok = [ak.run(m, tok, ak.question(task, a, b, "직업"), ak.Tools(PEOPLE))["answer"] == ak.answer(task, a, b, "직업") for a, b in pairs()]
        res[task] = float(np.mean(ok)); print(f"{task:5s} {res[task]:.0%}")
    return res


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["ask"]
    {"train": train, "ask": ask, "eval": eval}[cmd](*args)
