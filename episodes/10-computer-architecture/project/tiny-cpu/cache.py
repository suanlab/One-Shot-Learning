"""캐시 시뮬레이터 (#10 컴퓨터 구조 한번에 끝내기)

주소를 차례로 읽을 때 캐시에 있으면 적중(hit), 없으면 부재(miss)입니다.
블록(한 번에 가져오는 덩어리) 단위로 가져오고, 세트마다 ways칸을 LRU로 관리합니다.
ways=1이면 직접 사상(direct-mapped), 세트가 1개면 완전 연관(fully associative)입니다.
"""


def simulate(addresses, size=64, block=8, ways=1):
    """size바이트 캐시. (적중 수, 기록[(주소, 블록, 세트, 적중?)])을 돌려줍니다."""
    sets = size // block // ways
    cache = [[] for _ in range(sets)]          # 세트마다 블록 번호 목록 (뒤가 가장 최근)
    hits, log = 0, []
    for a in addresses:
        blk = a // block
        st = blk % sets
        line = cache[st]
        hit = blk in line
        if hit:
            hits += 1
            line.remove(blk)
        elif len(line) == ways:
            line.pop(0)                         # 가장 오래 안 쓴 블록을 내보냄
        line.append(blk)
        log.append((a, blk, st, hit))
    return hits, log


def row_major(n, m):
    """2차원 배열을 행 순서로 읽을 때의 주소 (한 칸 = 1바이트)"""
    return [i * m + j for i in range(n) for j in range(m)]


def col_major(n, m):
    """같은 배열을 열 순서로 읽을 때의 주소"""
    return [i * m + j for j in range(m) for i in range(n)]


if __name__ == "__main__":
    for name, addrs in [("행 순서", row_major(32, 32)), ("열 순서", col_major(32, 32))]:
        h, _ = simulate(addrs, size=256, block=16)
        print(f"{name}: 적중률 {h / len(addrs):.1%}")
