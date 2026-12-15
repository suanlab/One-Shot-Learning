"""maze-solver: 미로 생성과 네 가지 탐색이 길을 찾고, 최단성(BFS · Dijkstra · A*)을 지키는지 확인합니다."""
from maze import SOLVERS, WALL, astar, bfs, dijkstra, make_maze, path_cost


def test_maze_shape_and_border():
    m = make_maze(13, 21, seed=1)
    assert len(m) == 13 and all(len(r) == 21 for r in m)
    assert set(m[0]) == {WALL} and set(m[-1]) == {WALL}


def test_all_solvers_reach_goal():
    m = make_maze(21, 31, seed=7)
    s, g = (1, 1), (19, 29)
    for name, f in SOLVERS.items():
        path, _ = f(m, s, g)
        assert path[0] == s and path[-1] == g, name
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(path, path[1:])), name


def test_optimality():
    m = make_maze(21, 31, seed=3)
    s, g = (1, 1), (19, 29)
    d, a, b = dijkstra(m, s, g), astar(m, s, g), bfs(m, s, g)
    assert path_cost(m, d[0]) == path_cost(m, a[0])     # A*도 Dijkstra와 같은 최소 비용
    assert len(b[0]) <= len(d[0])                       # BFS는 칸 수로 가장 짧음
    assert len(a[1]) <= len(d[1])                       # A*가 덜 살펴봄
