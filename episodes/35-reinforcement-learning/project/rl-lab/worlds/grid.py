"""격자 세계: 미로(maze)와 절벽(cliff). 동적 계획법을 위해 전이 확률 P도 함께 줌.

칸 기호: S 출발 · G 도착 · # 벽 · C 절벽(떨어지면 −100, 출발로) · . 빈칸
행동: 0 위 · 1 오른쪽 · 2 아래 · 3 왼쪽
"""
import numpy as np

LAYOUTS = {
    "maze": [
        "S..#....",
        ".#.#.##.",
        ".#...#..",
        ".####.#.",
        "......#.",
        ".##.#.#.",
        "....#..G",
    ],
    "cliff": [
        "............",
        "............",
        "............",
        "SCCCCCCCCCCG",
    ],
}
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ["↑", "→", "↓", "←"]


class GridWorld:
    def __init__(self, layout="maze", slip=0.0, step_reward=-1.0, goal_reward=0.0, cliff_reward=-100.0, max_steps=200, seed=0,
                 bonus=None, potential=None, gamma=.95):
        """bonus: {칸 번호: 들어갈 때마다 받는 보상} · potential: 칸마다 Φ(s) — 보상에 γΦ(s') − Φ(s)를 더함 (잠재 기반 보상 설계)."""
        self.bonus, self.potential, self.gamma = bonus or {}, potential, gamma
        self.grid = [list(r) for r in LAYOUTS[layout]] if isinstance(layout, str) else [list(r) for r in layout]
        self.H, self.W = len(self.grid), len(self.grid[0])
        self.nS, self.nA = self.H * self.W, 4
        self.slip, self.max_steps = slip, max_steps
        self.r_step, self.r_goal, self.r_cliff = step_reward, goal_reward, cliff_reward
        self.start = self._find("S")
        self.goal = self._find("G")
        self.rng = np.random.default_rng(seed)
        self.P = self._model()

    def _find(self, ch):
        for i, row in enumerate(self.grid):
            if ch in row: return i * self.W + row.index(ch)

    def cell(self, s):
        return self.grid[s // self.W][s % self.W]

    def _move(self, s, a):
        """한 칸 이동 → (다음 칸, 보상, 끝났나)."""
        r, c = divmod(s, self.W)
        dr, dc = MOVES[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.H and 0 <= nc < self.W) or self.grid[nr][nc] == "#":
            nr, nc = r, c                                   # 벽 · 바깥이면 제자리
        ns = nr * self.W + nc
        if self.grid[nr][nc] == "C":
            return self.start, self.r_cliff, False          # 절벽: 큰 벌점 후 출발로
        done = ns == self.goal
        rew = (self.r_goal if done else self.r_step) + self.bonus.get(ns, 0.0)
        if self.potential is not None:
            rew += (0.0 if done else self.gamma * self.potential[ns]) - self.potential[s]
        return ns, rew, done

    def _model(self):
        """P[s][a] = [(확률, 다음 칸, 보상, 끝)] — 미끄러지면 양옆으로."""
        P = {}
        for s in range(self.nS):
            P[s] = {}
            for a in range(4):
                if s == self.goal or self.cell(s) in "#C":
                    P[s][a] = [(1.0, s, 0.0, True)]; continue
                outs = [(1 - self.slip, a)] + ([(self.slip / 2, (a + 1) % 4), (self.slip / 2, (a + 3) % 4)] if self.slip else [])
                P[s][a] = [(p, *self._move(s, b)) for p, b in outs]
        return P

    def reset(self):
        self.s, self.t = self.start, 0
        return self.s

    def step(self, a):
        if self.slip and self.rng.random() < self.slip:
            a = (a + (1 if self.rng.random() < .5 else 3)) % 4
        self.s, r, done = self._move(self.s, a)
        self.t += 1
        return self.s, r, done, self.t >= self.max_steps

    def distances(self):
        """도착점까지 최단 걸음 수 (벽은 큰 값)."""
        from collections import deque
        d = np.full(self.nS, 99.0); d[self.goal] = 0; q = deque([self.goal])
        while q:
            u = q.popleft()
            for a in range(4):
                r, c = divmod(u, self.W); nr, nc = r + MOVES[a][0], c + MOVES[a][1]
                if 0 <= nr < self.H and 0 <= nc < self.W and self.grid[nr][nc] not in "#" and d[nr * self.W + nc] > d[u] + 1:
                    d[nr * self.W + nc] = d[u] + 1; q.append(nr * self.W + nc)
        return d

    def walls(self):
        return np.array([[ch == "#" for ch in row] for row in self.grid])
