# 내 가계부 (my-ledger)

#03 파이썬 한번에 끝내기의 실습 프로그램입니다. `ledger.csv`를 읽어 항목별 지출 합계를 큰 순서로, 막대와 함께 출력합니다.
금액이 숫자가 아닌 줄은 건너뛰고 몇 번째 줄인지 알려 줍니다.

```bash
uv run main.py              # ledger.csv 읽기
uv run main.py 내가계부.csv   # 다른 파일 읽기
```

표준 라이브러리만 쓰므로 `python main.py`로도 실행됩니다. 파이썬 3.10 이상.

ⓒ 2027 [SuanLab](https://suanlab.com) · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) | All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
