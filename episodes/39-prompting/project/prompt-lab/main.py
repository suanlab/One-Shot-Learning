"""prompt-lab: 글자 바꾸기 과제 · 덧셈으로 학습한 작은 GPT에게 「묻는 법」을 바꿔 보는 실험실 (CPU 5분 안팎 학습).

    uv run main.py train                          # 과제 섞어 학습 → out/model.pt
    uv run main.py ask "[지시: 거꾸로] 문제 abcd>"    # 프롬프트를 그대로 넣고 답 받기
    uv run main.py compare 거꾸로                  # 같은 문제 40개를 프롬프트 다섯 가지로 → 정답률 표
    uv run main.py vote 482+379 5                 # 단계별 풀이를 5번 뽑아 다수결
"""
import sys
from pathlib import Path

import numpy as np
import torch

from tasks import task_item, add_item, TASKS
import pkit as pk

OUT = Path(__file__).parent / "out"
CFG = dict(d=96, layers=3, heads=4, ctx=80)
torch.set_num_threads(2)


def sampler(rng, n):
    """학습용 문제: 글자 바꾸기 75% + 세 자리 덧셈 25% (매 걸음 새로 뽑음)."""
    return [add_item(rng, digits=3) if rng.random() < .25 else task_item(rng) for _ in range(n)]


def train(steps=4000):
    tok = pk.Chars()
    pk.set_seed(0)
    m = pk.GPT(len(tok), **CFG)
    h = pk.train(m, tok, sampler, steps=int(steps), bs=48, lr=2e-3)
    OUT.mkdir(exist_ok=True); torch.save(m.state_dict(), OUT / "model.pt")
    print(f"{int(steps)}걸음 · {h['seconds']:.0f}초 · 파라미터 {sum(p.numel() for p in m.parameters()):,}개 · 손실 {h['loss'][0]:.2f} → {h['loss'][-1]:.2f}")
    return m


def load():
    tok = pk.Chars()
    m = pk.GPT(len(tok), **CFG); m.load_state_dict(torch.load(OUT / "model.pt", weights_only=True))
    return m.eval(), tok


def ask(prompt="[지시: 거꾸로] 문제 abcd>"):
    m, tok = load()
    out = pk.answer(m, tok, prompt)
    print(f"{prompt}{out};")
    return out


def compare(task="거꾸로", n=40):
    m, tok = load()
    rng = np.random.default_rng(1)
    base = [task_item(rng, task, 3, True) for _ in range(int(n))]
    words = [p.split("문제 ")[1][:-1] for p, _, _ in base]
    exs = [[s.split(">") for s in p.split("] ")[1].split("; ")[:-1]] for p, _, _ in base]
    forms = {"문제만": lambda w, e: f"문제 {w}>",
             "지시": lambda w, e: f"[지시: {task}] 문제 {w}>",
             "예시 1개": lambda w, e: "".join(f"{x}>{y}; " for x, y in e[:1]) + f"문제 {w}>",
             "예시 3개": lambda w, e: "".join(f"{x}>{y}; " for x, y in e) + f"문제 {w}>",
             "지시 + 예시 3개": lambda w, e: f"[지시: {task}] " + "".join(f"{x}>{y}; " for x, y in e) + f"문제 {w}>"}
    res = {}
    for name, f in forms.items():
        res[name] = float(np.mean([pk.correct(pk.answer(m, tok, f(w, e)), a) for w, e, (_, a, _) in zip(words, exs, base)]))
        print(f"{name:10s} {res[name]:.0%}")
    return res


def vote(problem="482+379", n=5):
    m, tok = load()
    p = f"[지시: 덧셈 단계별] 문제 {problem}="
    best, cnt, outs = pk.vote(m, tok, p, int(n))
    print(f"{problem} → 뽑은 답 {outs} → 다수결 {best} ({cnt}/{int(n)}표) · 정답 {eval(problem)}")
    return best


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["ask"]
    {"train": train, "ask": ask, "compare": compare, "vote": vote}[cmd](*args)
