# 운영체제 시뮬레이터 (os-sim)

「#09 운영체제 한번에 끝내기」 실습 프로젝트입니다. 운영체제가 내리는 두 가지 결정을 직접 흉내 냅니다.

| 결정 | 방법 | 파일 |
| --- | --- | --- |
| 다음에 누구에게 CPU를 줄까? | FCFS · SJF · SRTF · 라운드 로빈 · 우선순위 | `scheduler.py` |
| 메모리가 꽉 차면 어떤 페이지를 내보낼까? | FIFO · LRU · OPT | `paging.py` |

## 실행

```bash
uv run main.py sched                          # 같은 작업 다섯 개를 다섯 가지 스케줄링으로 비교
uv run main.py sched --quantum 4 --png sched.png
uv run main.py paging --frames 3              # 세 가지 페이지 교체 비교
uv run main.py paging --frames 4 --refs 7 0 1 2 0 3 0 4 2 3 0 3 2
```

스케줄링 결과에는 평균 대기 시간 · 반환 시간 · 응답 시간과 문맥 교환 횟수, 글자로 그린 간트 차트가 나옵니다. 페이지 교체 결과에는 페이지 부재 횟수와 참조마다의 적중(·) · 부재(✗)가 나옵니다.

## 더 해 보기

- `main.py`의 `JOBS`를 바꿔 SJF가 긴 작업을 굶기는(기아) 경우를 만들어 봅니다.
- 라운드 로빈의 `--quantum`을 1부터 10까지 바꾸며 응답 시간과 문맥 교환이 어떻게 바뀌는지 봅니다.
- `paging.py`에 시계(Clock) 알고리즘을 추가해 LRU와 비교합니다.

© SuanLab · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) · All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
