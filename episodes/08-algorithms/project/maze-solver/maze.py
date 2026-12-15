"""미로 만들기와 풀기 — #08 알고리즘 한번에 끝내기 실습

- 만들기: 무작위 깊이 우선 탐색(백트래킹)으로 「길이 하나뿐인」 미로를 만들고, 벽을 조금 허물어 여러 길을 만듭니다.
- 풀기: BFS · DFS · Dijkstra · A* 네 가지로 풀고, 살펴본 칸 수와 길이를 비교합니다.
미로는 문자열 목록입니다. '#' 벽, '.' 길, '~' 진흙(지나가는 데 5만큼 듭니다).
"""
import heapq
import random
from collections import deque

WALL, ROAD, MUD = "#", ".", "~"
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # 위 · 아래 · 왼쪽 · 오른쪽


def make_maze(h=31, w=45, seed=None, loops=0.3, mud=0.1):
    """h × w 미로 (홀수 크기). loops: 허물 벽 비율, mud: 진흙 비율"""
    rng = random.Random(seed)
    g = [[WALL] * w for _ in range(h)]
    start = (1, 1)
    g[1][1] = ROAD
    stack = [start]                                  # 백트래킹 = 스택으로 하는 DFS
    while stack:
        r, c = stack[-1]
        nxt = [(r + 2 * dr, c + 2 * dc, dr, dc) for dr, dc in MOVES
               if 0 < r + 2 * dr < h - 1 and 0 < c + 2 * dc < w - 1 and g[r + 2 * dr][c + 2 * dc] == WALL]
        if not nxt:
            stack.pop()                              # 막혔으니 한 칸 되돌아감
            continue
        nr, nc, dr, dc = rng.choice(nxt)
        g[r + dr][c + dc] = ROAD                     # 사이의 벽을 허물고
        g[nr][nc] = ROAD
        stack.append((nr, nc))
    inner = [(r, c) for r in range(1, h - 1) for c in range(1, w - 1) if g[r][c] == WALL and (r + c) % 2 == 1]
    for r, c in rng.sample(inner, int(len(inner) * loops)):
        g[r][c] = ROAD                               # 길을 여러 개로
    roads = [(r, c) for r in range(h) for c in range(w) if g[r][c] == ROAD and (r, c) not in ((1, 1), (h - 2, w - 2))]
    for r, c in rng.sample(roads, int(len(roads) * mud)):
        g[r][c] = MUD
    return ["".join(row) for row in g]


def neighbors(maze, cell):
    r, c = cell
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if 0 <= nr < len(maze) and 0 <= nc < len(maze[0]) and maze[nr][nc] != WALL:
            yield (nr, nc)


def cost(maze, cell):
    return 5 if maze[cell[0]][cell[1]] == MUD else 1


def _path(parent, goal):
    if goal not in parent:
        return []
    path, v = [], goal
    while v is not None:
        path.append(v)
        v = parent[v]
    return path[::-1]


def bfs(maze, start, goal):
    """큐: 가까운 칸부터. 칸 수로 가장 짧은 길"""
    parent, order = {start: None}, []
    q = deque([start])
    while q:
        u = q.popleft()
        order.append(u)
        if u == goal:
            break
        for v in neighbors(maze, u):
            if v not in parent:
                parent[v] = u
                q.append(v)
    return _path(parent, goal), order


def dfs(maze, start, goal):
    """스택: 한 방향으로 끝까지. 길은 찾지만 가장 짧다는 보장이 없음"""
    parent, order, seen = {start: None}, [], set()
    stack = [start]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        order.append(u)
        if u == goal:
            break
        for v in neighbors(maze, u):
            if v not in seen:
                parent[v] = u
                stack.append(v)
    return _path(parent, goal), order


def dijkstra(maze, start, goal, heuristic=None):
    """힙: 지금까지 비용이 가장 작은 칸부터. heuristic을 주면 A*"""
    h = heuristic or (lambda c: 0)
    dist, parent, order, done = {start: 0}, {start: None}, [], set()
    pq = [(h(start), 0, start)]
    while pq:
        _, d, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        order.append(u)
        if u == goal:
            break
        for v in neighbors(maze, u):
            nd = d + cost(maze, v)
            if nd < dist.get(v, float("inf")):
                dist[v], parent[v] = nd, u
                heapq.heappush(pq, (nd + h(v), nd, v))
    return _path(parent, goal), order


def astar(maze, start, goal):
    """A*: Dijkstra + 「목표까지 남은 거리 어림값」(맨해튼 거리)"""
    return dijkstra(maze, start, goal, heuristic=lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1]))


SOLVERS = {"BFS": bfs, "DFS": dfs, "Dijkstra": dijkstra, "A*": astar}


def path_cost(maze, path):
    return sum(cost(maze, c) for c in path[1:])


def show(maze, path=(), seen=()):
    """글자로 그리기: ● 길, · 살펴본 칸"""
    path, seen = set(path), set(seen)
    out = []
    for r, row in enumerate(maze):
        line = []
        for c, ch in enumerate(row):
            if ch == WALL:
                line.append("█")
            elif (r, c) in path:
                line.append("●")
            elif (r, c) in seen:
                line.append("·")
            else:
                line.append("~" if ch == MUD else " ")
        out.append("".join(line))
    return "\n".join(out)
