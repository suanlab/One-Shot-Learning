"""arch-lab: 토큰 믹서(어텐션 · 지역 · 선형 · SSM · 선택적 SSM)와 전문가 혼합 비교 (CPU 몇 분).

    uv run main.py recall 어텐션           # 기억 회상(열쇠-값 4쌍) 학습 → 정답률
    uv run main.py recall "선택적 SSM" 어텐션 # 층마다 토큰 믹서를 골라 하이브리드로
    uv run main.py speed                    # 길이에 따른 한 층의 계산 시간
"""
import sys
import torch

import archkit as ak

torch.set_num_threads(2)

if __name__ == "__main__":
    if sys.argv[1] == "recall":
        layers = sys.argv[2:] if len(sys.argv) > 3 else sys.argv[2:] * 2
        X, Y = ak.mqar(20000, pairs=4, seed=0); XT, YT = ak.mqar(1000, pairs=4, seed=1)
        ak.set_seed(0); m = ak.Net(layers); h = ak.train(m, X, Y, steps=2000)
        print(f"{' + '.join(layers)}: 파라미터 {sum(p.numel() for p in m.parameters()):,} · {h['seconds']:.0f}초 · 시험 정답률 {ak.mqar_acc(m, XT, YT):.0%}")
    elif sys.argv[1] == "speed":
        for k in ak.MIXERS:
            mod = ak.MIXERS[k](64).eval()
            print(f"{k:8s}", " · ".join(f"길이 {L} {1000 * ak.timeit(lambda: mod(torch.randn(1, L, 64))):.1f}ms" for L in [256, 1024, 2048]))
