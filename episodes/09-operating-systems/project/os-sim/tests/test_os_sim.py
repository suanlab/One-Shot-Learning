"""os-sim: 스케줄러 다섯 가지와 페이지 교체 세 가지의 교과서 예제를 확인합니다."""
from paging import simulate
from scheduler import ALGOS, fcfs, round_robin, sjf, stats

PROCS = [("P1", 0, 8, 3), ("P2", 1, 4, 1), ("P3", 2, 9, 4), ("P4", 3, 5, 2)]


def test_every_algorithm_runs_all_work():
    for name, f in ALGOS.items():
        done = {}
        for n, a, b in f(PROCS):
            if n:
                done[n] = done.get(n, 0) + (b - a)
        assert done == {p[0]: p[2] for p in PROCS}, name


def test_fcfs_waiting_times():
    rows, avg, _ = stats(PROCS, fcfs(PROCS))
    assert [r["waiting"] for r in rows] == [0, 7, 10, 18] and avg["waiting"] == 8.75


def test_sjf_beats_fcfs_on_average_wait():
    assert stats(PROCS, sjf(PROCS))[1]["waiting"] < stats(PROCS, fcfs(PROCS))[1]["waiting"]


def test_round_robin_switches_more():
    assert stats(PROCS, round_robin(PROCS, 2))[2] > stats(PROCS, fcfs(PROCS))[2]


def test_paging_textbook_example():
    refs = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1]
    faults = {p: simulate(refs, 3, p)[0] for p in ("FIFO", "LRU", "OPT")}
    assert faults == {"FIFO": 15, "LRU": 12, "OPT": 9}
