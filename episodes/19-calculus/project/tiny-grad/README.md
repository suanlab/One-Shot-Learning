# 나만의 자동 미분 (tiny-grad)

「미적분 한번에 끝내기」 실습 프로젝트입니다. 숫자 하나하나가 어떤 연산으로 만들어졌는지 기억했다가, 연쇄 법칙으로 기울기를 거꾸로 구하는 작은 자동 미분 엔진을 파이썬 기본 문법만으로 만듭니다. 이 엔진으로 신경망을 만들고, 경사하강법(SGD)과 Adam으로 XOR을 배웁니다. PyTorch의 `loss.backward()`가 하는 일을 직접 만들어 보는 것입니다.

```bash
uv sync --group dev
uv run pytest -q          # 자동 미분 = 수치 미분, 신경망이 XOR을 배우는지 검사
uv run main.py check      # 자동 미분과 수치 미분 비교
uv run main.py graph      # 계산 그래프의 값과 기울기
uv run main.py xor        # SGD vs Adam으로 XOR 배우기
```

| 파일 | 내용 |
| --- | --- |
| `tgrad/engine.py` | `Value`: 값 · 기울기 · 국소 미분을 기억하고 `backward()`로 연쇄 법칙 |
| `tgrad/numgrad.py` | 수치 미분 (검산용) |
| `tgrad/nn.py` | 뉴런 · 다층 신경망 · 평균 제곱 오차 |
| `tgrad/optim.py` | 경사하강법(모멘텀) · Adam |

ⓒ 2027 SuanLab · 이수안컴퓨터연구소 | All Rights Reserved
