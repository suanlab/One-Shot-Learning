# ttt-lab · 테스트 시간 실험실

「테스트 시간 학습 한번에 끝내기」(#47)의 실습입니다. 깨끗한 도형 그림으로 학습한 작은 CNN을 잡음 · 흐림 · 어둡게 · 밝은 배경 · 반전된 시험 그림에 **시험 때** 적응시키고(BN 통계 · TENT · TTT · TTA · 계속 바뀌는 분포), 네 자리 덧셈을 푸는 작은 GPT에 **시험 때 계산**을 더 써서(여러 번 뽑기 · 다수결 · 자기 확신 · 검산기) 정답률을 올립니다. 외부 데이터 없이 PyTorch만 씁니다.

```bash
uv sync --group dev
uv run pytest -q              # 데이터 · 적응 방법 · 덧셈 도구 · 뽑기 (4개)
uv run main.py adapt          # 분포 이동 다섯 가지 × 적응 방법 다섯 가지 (1분 남짓)
uv run main.py reason 16      # 덧셈: 한 번 vs 16번 뽑아 고르기 (1분 남짓)
```

| 파일 | 하는 일 |
| --- | --- |
| `tttkit/data.py` | 도형 그림 · 분포 이동 다섯 가지 · 회전 보조 과제 |
| `tttkit/model.py` | BN이 있는 CNN(도형 머리 + 회전 머리) · 작은 GPT |
| `tttkit/adapt.py` | 원래 학습 · BN 통계 · TENT · TTT · TTA · 계속 바뀌는 분포 |
| `tttkit/reason.py` | 네 자리 덧셈 · 풀이기 학습 · 뽑기 · 다수결 · 검산기 |
| `main.py` | adapt · reason |

GPU가 없어도 됩니다.
