"""CPU 스케줄러 시뮬레이터 — #09 운영체제 한번에 끝내기 실습

프로세스: (이름, 도착 시각, 실행 시간, 우선순위) — 우선순위는 숫자가 작을수록 먼저
결과: 타임라인 [(이름 또는 None, 시작, 끝), ...]
"""
from collections import deque


def _merge(tl):
    out = []
    for n, a, b in tl:
        if out and out[-1][0] == n and out[-1][2] == a:
            out[-1] = (n, out[-1][1], b)
        else:
            out.append((n, a, b))
    return out


def fcfs(procs):
    """먼저 온 순서대로 끝까지 (비선점)"""
    t, tl = 0, []
    for name, arr, burst, *_ in sorted(procs, key=lambda p: p[1]):
        if t < arr:
            tl.append((None, t, arr))
            t = arr
        tl.append((name, t, t + burst))
        t += burst
    return tl


def _nonpreemptive(procs, key):
    left = sorted(procs, key=lambda p: p[1])
    t, tl = 0, []
    while left:
        ready = [p for p in left if p[1] <= t]
        if not ready:
            nxt = min(p[1] for p in left)
            tl.append((None, t, nxt))
            t = nxt
            continue
        p = min(ready, key=key)
        tl.append((p[0], t, t + p[2]))
        t += p[2]
        left.remove(p)
    return tl


def sjf(procs):
    """도착한 것 중 실행 시간이 가장 짧은 것부터 끝까지 (비선점)"""
    return _nonpreemptive(procs, key=lambda p: (p[2], p[1]))


def priority(procs):
    """도착한 것 중 우선순위가 가장 높은(숫자가 작은) 것부터 (비선점)"""
    return _nonpreemptive(procs, key=lambda p: (p[3] if len(p) > 3 else 0, p[1]))


def srtf(procs):
    """남은 시간이 가장 짧은 것을 매 순간 고름 (선점형 SJF)"""
    remain = {p[0]: p[2] for p in procs}
    arrive = {p[0]: p[1] for p in procs}
    t, tl = 0, []
    while any(remain.values()):
        ready = [n for n in remain if remain[n] and arrive[n] <= t]
        if not ready:
            nxt = min(arrive[n] for n in remain if remain[n])
            tl.append((None, t, nxt))
            t = nxt
            continue
        n = min(ready, key=lambda n: (remain[n], arrive[n]))
        tl.append((n, t, t + 1))
        remain[n] -= 1
        t += 1
    return _merge(tl)


def round_robin(procs, quantum=2):
    """도착 순서대로 quantum만큼씩 돌아가며 (선점)"""
    ps = sorted(procs, key=lambda p: p[1])
    remain = {p[0]: p[2] for p in ps}
    q, i, t, tl = deque(), 0, 0, []

    def admit(upto):
        nonlocal i
        while i < len(ps) and ps[i][1] <= upto:
            q.append(ps[i][0])
            i += 1
    admit(0)
    while q or i < len(ps):
        if not q:
            tl.append((None, t, ps[i][1]))
            t = ps[i][1]
            admit(t)
            continue
        n = q.popleft()
        run = min(quantum, remain[n])
        tl.append((n, t, t + run))
        t += run
        remain[n] -= run
        admit(t)                      # 그사이 도착한 프로세스가 먼저 줄을 섬
        if remain[n]:
            q.append(n)               # 다 못 끝났으면 줄 맨 뒤로
    return _merge(tl)


ALGOS = {"FCFS": fcfs, "SJF": sjf, "SRTF": srtf, "RR": round_robin, "우선순위": priority}


def stats(procs, tl):
    finish, first = {}, {}
    for n, a, b in tl:
        if n is None:
            continue
        finish[n] = max(finish.get(n, 0), b)
        first.setdefault(n, a)
    rows = []
    for name, arr, burst, *_ in procs:
        ta = finish[name] - arr
        rows.append(dict(name=name, turnaround=ta, waiting=ta - burst, response=first[name] - arr))
    avg = {k: sum(r[k] for r in rows) / len(rows) for k in ("turnaround", "waiting", "response")}
    switches = sum(1 for (n1, _, _), (n2, _, _) in zip(tl, tl[1:]) if n1 and n2 and n1 != n2)
    return rows, avg, switches


def ascii_gantt(procs, tl, width=1):
    """글자로 그린 간트 차트"""
    T = max(b for _, _, b in tl)
    lines = []
    for name, *_ in procs:
        row = [" "] * T
        for n, a, b in tl:
            if n == name:
                for x in range(a, b):
                    row[x] = "█"
        lines.append(f"{name:>3} |" + "".join(c * width for c in row) + "|")
    lines.append("    " + "".join(f"{t:<{5 * width}}" for t in range(0, T + 1, 5)))
    return "\n".join(lines)
