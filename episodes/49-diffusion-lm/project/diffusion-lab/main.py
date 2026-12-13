"""diffusion-lab: 자기 회귀 vs 마스크 확산 언어 모델 (CPU 몇 분).

    uv run main.py compare [걸음] # AR과 확산 LM을 같은 크기로 학습 → 맞는 문장 비율 · 시간
    uv run main.py steps          # 확산 LM: 채우는 단계 수(1 ~ 9)와 순서(무작위 · 확신)에 따른 품질
    uv run main.py infill         # 가운데 채우기 「12+__=057」: 확산은 바로, AR은 못 함
"""
import sys
import time
import torch

import dlmkit as dk

torch.set_num_threads(2)
X = dk.make(100_000, 0)


def models(steps=3000):
    ar = dk.LM(dk.VOCAB + 1, dk.L + 1, True); ha = dk.train(ar, X, "ar", steps=steps, bos=dk.BOS)
    df = dk.LM(dk.VOCAB, dk.L, False); hd = dk.train(df, X, "mdm", steps=steps)
    return ar, df, ha, hd


def rate(out):
    return sum(dk.valid(dk.decode(o)) for o in out) / len(out)


def compare():
    ar, df, ha, hd = models(STEPS)
    t = time.time(); a = rate(dk.ar_generate(ar, 500, dk.BOS)); ta = time.time() - t
    t = time.time(); d = rate(dk.diffuse(df, 500, 9, "confident")); td = time.time() - t
    print(f"AR   학습 {ha['seconds']:.0f}초 · 맞는 문장 {a:.0%} · 생성 {ta:.2f}초")
    print(f"확산 학습 {hd['seconds']:.0f}초 · 맞는 문장 {d:.0%} · 생성 {td:.2f}초 (9단계)")


def steps():
    _, df, _, _ = models(STEPS)
    for order in ("random", "confident"):
        print(order, " ".join(f"{k}단계 {rate(dk.diffuse(df, 500, k, order)):.0%}" for k in (1, 2, 3, 5, 9)))


def infill():
    ar, df, _, _ = models(STEPS); T = dk.make(500, 9); init = T.clone(); init[:, 3:5] = dk.MASK
    out = dk.diffuse(df, 500, 2, "random", init=init)
    print(f"확산 가운데 채우기 정답 {rate(out):.0%}  예: {dk.decode(init[0])} → {dk.decode(out[0])}")
    out = dk.ar_generate(ar, 500, dk.BOS, prefix=T[:, :3])
    keep = (out[:, 5:] == T[:, 5:]).all(1).float().mean()
    print(f"AR은 뒤(=c)를 볼 수 없어 b를 아무거나 쓰고 c를 다시 계산: 원래 c와 같은 비율 {keep:.0%}")


STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000   # 학습 걸음 (빨리 보려면 500)

if __name__ == "__main__":
    {"compare": compare, "steps": steps, "infill": infill}[sys.argv[1] if len(sys.argv) > 1 else "compare"]()
