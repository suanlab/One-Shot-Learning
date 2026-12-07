"""운영체제 시뮬레이터

    uv run main.py sched                     # 다섯 가지 스케줄링을 같은 작업으로 비교
    uv run main.py sched --quantum 4 --png sched.png
    uv run main.py paging --frames 3          # 세 가지 페이지 교체 비교
    uv run main.py paging --frames 4 --refs 7 0 1 2 0 3 0 4 2 3 0 3 2
"""
import argparse

import paging
import scheduler

JOBS = [("P1", 0, 8, 3), ("P2", 1, 4, 1), ("P3", 2, 9, 4), ("P4", 3, 5, 2), ("P5", 6, 2, 1)]
REFS = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1]


def run_sched(args):
    print("작업 (이름, 도착, 실행 시간, 우선순위):", JOBS, "\n")
    results = {}
    for name, algo in scheduler.ALGOS.items():
        tl = algo(JOBS, args.quantum) if name == "RR" else algo(JOBS)
        rows, avg, sw = scheduler.stats(JOBS, tl)
        results[name] = tl
        label = f"{name}(q={args.quantum})" if name == "RR" else name
        print(f"■ {label}  평균 대기 {avg['waiting']:.1f} · 평균 반환 {avg['turnaround']:.1f} · 평균 응답 {avg['response']:.1f} · 문맥 교환 {sw}번")
        print(scheduler.ascii_gantt(JOBS, tl), "\n")
    if args.png:
        save_png(results, args.png)
        print("그림 저장:", args.png)


def run_paging(args):
    refs = args.refs or REFS
    print(f"참조 순서 ({len(refs)}개): {' '.join(map(str, refs))}  ·  메모리 칸 {args.frames}개\n")
    for pol in paging.POLICIES:
        faults, steps = paging.simulate(refs, args.frames, pol)
        marks = "".join("✗" if f else "·" for _, _, f, _ in steps)
        print(f"{pol:<5} 페이지 부재 {faults:>2}번  {marks}")
    print("\n✗ 부재(디스크에서 읽어 옴) · 적중")


def save_png(results, path):
    import matplotlib.pyplot as plt
    colors = {"P1": "#427EF0", "P2": "#6D319E", "P3": "#003096", "P4": "#A842EA", "P5": "#F08C00"}
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 1.3 * len(results)), sharex=True)
    for ax, (name, tl) in zip(axes, results.items()):
        for n, a, b in tl:
            if n:
                ax.barh(0, b - a, left=a, color=colors.get(n, "#999"), edgecolor="white")
                ax.text((a + b) / 2, 0, n, ha="center", va="center", color="white", fontsize=9)
        ax.set_yticks([]); ax.set_ylabel(name, rotation=0, ha="right", va="center")
    axes[-1].set_xlabel("시각")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description="운영체제 시뮬레이터: CPU 스케줄링 · 페이지 교체")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sched", help="CPU 스케줄링 비교")
    s.add_argument("--quantum", type=int, default=2, help="라운드 로빈의 시간 할당량")
    s.add_argument("--png", help="간트 차트를 그림으로 저장")
    p = sub.add_parser("paging", help="페이지 교체 비교")
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--refs", type=int, nargs="*")
    args = ap.parse_args()
    run_sched(args) if args.cmd == "sched" else run_paging(args)


if __name__ == "__main__":
    main()
