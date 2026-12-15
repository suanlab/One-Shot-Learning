# 미로 만들고 풀기 (maze-solver)

「#08 알고리즘 한번에 끝내기」 실습 프로젝트입니다. 백트래킹으로 미로를 만들고, 네 가지 탐색 알고리즘으로 풀어 비교합니다.

| 하는 일 | 알고리즘 | 자료구조 |
| --- | --- | --- |
| 미로 만들기 | 무작위 깊이 우선 탐색(백트래킹) | 스택 |
| 칸 수로 가장 짧은 길 | BFS | 큐 (deque) |
| 일단 길 하나 찾기 | DFS | 스택 |
| 비용(진흙 = 5)이 가장 작은 길 | Dijkstra | 힙 (heapq) |
| 같은 길을 더 적게 살펴보고 찾기 | A* (맨해튼 거리 어림값) | 힙 (heapq) |

## 실행

```bash
uv run main.py                                   # 31 × 45 미로를 네 가지 방법으로 풀고 비교
uv run main.py --size 41 61 --seed 7 --mud 0.15 --png maze.png
```

옵션: `--size H W`(홀수), `--seed`(같은 수면 같은 미로), `--loops`(허물 벽 비율, 클수록 길이 여러 갈래), `--mud`(진흙 비율), `--png`(네 풀이를 그림으로 저장).

## 파일

- `maze.py`: 미로 만들기(`make_maze`) · 풀기(`bfs`, `dfs`, `dijkstra`, `astar`) · 글자로 그리기(`show`)
- `main.py`: 터미널에서 실행하는 비교 화면과 그림 저장

## 더 해 보기

- A*의 어림값을 0으로 바꾸면 Dijkstra와 똑같아지는지 확인합니다.
- 대각선 이동을 더하고 어림값을 바꿔 봅니다.
- 진흙 비용을 바꾸며 BFS와 Dijkstra의 길이 언제 갈라지는지 봅니다.

© SuanLab · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) · All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
