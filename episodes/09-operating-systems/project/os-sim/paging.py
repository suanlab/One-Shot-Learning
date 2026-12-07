"""페이지 교체 시뮬레이터 — 메모리 칸(프레임)이 모자랄 때 어떤 페이지를 내보낼까?"""


def simulate(refs, frames, policy="LRU"):
    """refs: 페이지 번호 목록, frames: 칸 수, policy: FIFO · LRU · OPT
    돌려주는 값: (부재 횟수, 단계 목록[(페이지, 칸 상태, 부재 여부, 내보낸 페이지)])"""
    mem, order, faults, steps = [], [], 0, []
    for i, p in enumerate(refs):
        if p in mem:
            if policy == "LRU":
                order.remove(p)
                order.append(p)                       # 방금 썼으니 가장 최근으로
            steps.append((p, list(mem), False, None))
            continue
        faults += 1
        out = None
        if len(mem) < frames:
            mem.append(p)
        else:
            if policy == "OPT":                       # 앞으로 가장 늦게 쓸 페이지
                future = refs[i + 1:]
                out = max(mem, key=lambda m: future.index(m) if m in future else len(future) + 1)
            else:                                     # FIFO: 가장 먼저 들어온 · LRU: 가장 오래 안 쓴
                out = order[0]
            order.remove(out)
            mem[mem.index(out)] = p
        order.append(p)
        steps.append((p, list(mem), True, out))
    return faults, steps


POLICIES = ["FIFO", "LRU", "OPT"]
