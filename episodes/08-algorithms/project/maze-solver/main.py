"""미로 만들고 풀기

    uv run main.py                       # 31 × 45 미로를 만들어 네 가지 방법으로 풀고 비교
    uv run main.py --size 41 61 --seed 7 --mud 0.15 --png maze.png
"""
import argparse
import time

from maze import SOLVERS, make_maze, path_cost, show


def main():
    ap = argparse.ArgumentParser(description="미로 만들고 풀기")
    ap.add_argument("--size", nargs=2, type=int, default=[31, 45], metavar=("H", "W"), help="미로 크기 (홀수)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--mud", type=float, default=0.1, help="진흙 칸 비율 (지나가는 데 5)")
    ap.add_argument("--loops", type=float, default=0.3, help="허물 벽 비율 (클수록 길이 여러 갈래)")
    ap.add_argument("--png", help="네 가지 풀이를 그림으로 저장할 파일 이름")
    args = ap.parse_args()

    h, w = (x | 1 for x in args.size)                     # 홀수로
    maze = make_maze(h, w, seed=args.seed, loops=args.loops, mud=args.mud)
    start, goal = (1, 1), (h - 2, w - 2)
    print(f"미로 {h} × {w} · 진흙 {args.mud:.0%} · seed {args.seed}\n")
    results = {}
    for name, solve in SOLVERS.items():
        t = time.perf_counter()
        path, order = solve(maze, start, goal)
        ms = (time.perf_counter() - t) * 1000
        results[name] = (path, order)
        pad = " " * (12 - sum(2 if ord(ch) > 0x1100 else 1 for ch in name))     # 한글은 두 칸 폭
        print(f"{name}{pad}살펴본 칸 {len(order):>5}  길이 {len(path) - 1:>4}칸  비용 {path_cost(maze, path):>4}  ({ms:.2f} ms)")
    print("\nA*로 찾은 길 (● 길, · 살펴본 칸, ~ 진흙)")
    print(show(maze, *results["A*"]))
    if args.png:
        save_png(maze, results, args.png)
        print(f"\n그림 저장: {args.png}")


def save_png(maze, results, path):
    import matplotlib.pyplot as plt
    import numpy as np
    base = np.array([[0 if ch == "#" else (2 if ch == "~" else 1) for ch in row] for row in maze], float)
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.4))
    for ax, (name, (p, order)) in zip(axes, results.items()):
        img = np.zeros(base.shape + (3,))
        img[base == 1] = (1, 1, 1)
        img[base == 2] = (0.85, 0.78, 0.62)
        for r, c in order:
            img[r, c] = (0.86, 0.90, 0.98)
        for r, c in p:
            img[r, c] = (0.99, 0.75, 0.0)
        ax.imshow(img, interpolation="nearest")
        ax.set_title(f"{name}: 살펴본 칸 {len(order)} · 길 {len(p) - 1}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
