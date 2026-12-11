"""KV 캐시 메모리 모의실험: 요청마다 최대 길이만큼 미리 잡기 vs 블록(페이지) 단위로 필요할 때 잡기 (PagedAttention의 아이디어)."""
import math


def reserve_max(lengths, max_len):
    """→ (잡은 칸, 실제로 쓴 칸)"""
    return len(lengths) * max_len, sum(lengths)


def paged(lengths, block=16):
    return sum(math.ceil(l / block) * block for l in lengths), sum(lengths)


def fit_count(memory, lengths, max_len=None, block=None):
    """메모리 칸 수 안에 동시에 들어가는 요청 수."""
    used, n = 0, 0
    for l in lengths:
        need = max_len if block is None else math.ceil(l / block) * block
        if used + need > memory: break
        used += need; n += 1
    return n
