"""ft-lab: 기본 모델(글자 과제 네 가지)을 만들고, 새 과제를 전체 미세 조정 · LoRA로 가르쳐 비교하는 실험실 (CPU 수 분).

    uv run main.py base                       # 기본 모델 사전 학습 → out/base.pt
    uv run main.py finetune 다음 full          # 전체 미세 조정 → out/다음-full.pt
    uv run main.py finetune 다음 lora 4        # LoRA (랭크 4) → out/다음-lora.pt (어댑터만)
    uv run main.py ask 다음 lora bdge          # 미세 조정한 모델에게 묻기
    uv run main.py report 다음 lora            # 새 과제 · 옛 과제 정답률
"""
import sys
from pathlib import Path

import numpy as np
import torch

from tasks import mixture, dataset, prompt
import ftkit as fk

OUT = Path(__file__).parent / "out"
CFG = dict(d=96, layers=3, heads=4, ctx=32)
torch.set_num_threads(2)


def base(steps=1500):
    """사전 학습: 옛 과제 네 가지를 매 걸음 새로 뽑아 학습."""
    tok = fk.Chars()
    fk.set_seed(0)
    m = fk.GPT(len(tok), **CFG)
    h = fk.train(m, tok, lambda rng, n: mixture(rng, n), steps=int(steps), bs=48, lr=2e-3, warmup=100, wd=.1)
    OUT.mkdir(exist_ok=True); torch.save(m.state_dict(), OUT / "base.pt")
    print(f"{int(steps)}걸음 · {h['seconds']:.0f}초 · 파라미터 {fk.count(m)[1]:,}개 · 손실 {np.mean(h['loss'][:50]):.2f} → {np.mean(h['loss'][-50:]):.3f}")
    return m


def load_base():
    tok = fk.Chars()
    m = fk.GPT(len(tok), **CFG); m.load_state_dict(torch.load(OUT / "base.pt", weights_only=True))
    return m.eval(), tok


def finetune(task="다음", method="lora", rank=4, n=200, steps=300, lr=None, seed=0):
    """task를 n개 데이터로 미세 조정. method: full(전체) · lora. → (모델, 기록)"""
    m, tok = load_base()
    if method == "lora": fk.add_lora(m, r=int(rank), alpha=2 * int(rank))
    lr = lr or (3e-3 if method == "lora" else 1e-3)
    h = fk.train(m, tok, dataset(task, int(n), seed=seed), steps=int(steps), lr=lr, seed=seed)
    OUT.mkdir(exist_ok=True)
    torch.save(fk.adapter(m) if method == "lora" else m.state_dict(), OUT / f"{task}-{method}.pt")
    tr, tot = fk.count(m)
    print(f"{task} · {method}{'' if method == 'full' else f' r={rank}'} · 학습 파라미터 {tr:,}/{tot:,} ({tr / tot:.1%}) · {h['seconds']:.0f}초")
    return m, h


def load(task="다음", method="lora", rank=4):
    m, tok = load_base()
    state = torch.load(OUT / f"{task}-{method}.pt", weights_only=True)
    if method == "lora":
        fk.add_lora(m, r=int(state[next(iter(state))].shape[0]), alpha=1); fk.load_adapter(m, state)
        for _, l in fk.loras(m): l.scale = 2.0
    else:
        m.load_state_dict(state)
    return m.eval(), tok


def ask(task="다음", method="lora", w="bdge"):
    m, tok = load(task, method)
    out = fk.answer(m, tok, prompt(task, w))
    print(f"{prompt(task, w)}{out};")
    return out


def report(task="다음", method="lora"):
    m, tok = load(task, method) if method != "base" else load_base()
    r = fk.report(m, tok, new=(task,))
    for k, v in r.items(): print(f"{k:8s} {v:.0%}")
    return r


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["report"]
    {"base": base, "finetune": finetune, "ask": ask, "report": report}[cmd](*args)
