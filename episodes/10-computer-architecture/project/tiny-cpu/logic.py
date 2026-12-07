"""논리 게이트로 만든 덧셈기 (#10 컴퓨터 구조 한번에 끝내기)

AND · OR · NOT 세 가지만으로 XOR, 반가산기, 전가산기, 8비트 덧셈기를 차례로 쌓습니다.
cpu.py의 ALU는 덧셈을 파이썬의 + 대신 이 덧셈기로 합니다.
"""


def AND(a, b):
    return a & b


def OR(a, b):
    return a | b


def NOT(a):
    return 1 - a


def XOR(a, b):
    """AND · OR · NOT으로 만든 XOR: 둘 중 하나만 1일 때 1"""
    return AND(OR(a, b), NOT(AND(a, b)))


def half_adder(a, b):
    """한 자리 덧셈: (합, 올림)"""
    return XOR(a, b), AND(a, b)


def full_adder(a, b, carry_in):
    """아랫자리 올림까지 더하는 한 자리 덧셈: (합, 올림)"""
    s1, c1 = half_adder(a, b)
    s2, c2 = half_adder(s1, carry_in)
    return s2, OR(c1, c2)


def to_bits(n, width=8):
    """정수 → 비트 목록 (맨 앞이 가장 낮은 자리)"""
    return [(n >> i) & 1 for i in range(width)]


def from_bits(bits):
    return sum(b << i for i, b in enumerate(bits))


def ripple_add(x, y, width=8, carry_in=0):
    """전가산기를 width개 이어 붙인 덧셈기. (결과, 마지막 올림, 자리마다의 올림)을 돌려줍니다."""
    a, b = to_bits(x, width), to_bits(y, width)
    out, carries, c = [], [], carry_in
    for i in range(width):
        s, c = full_adder(a[i], b[i], c)
        out.append(s)
        carries.append(c)
    return from_bits(out), c, carries


def ripple_sub(x, y, width=8):
    """뺄셈 = 2의 보수 더하기: x + (y를 뒤집고 1 더하기)"""
    inv = from_bits([NOT(b) for b in to_bits(y, width)])
    r, c, _ = ripple_add(x, inv, width, carry_in=1)
    return r, c


if __name__ == "__main__":
    for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        print(f"{a} {b} → XOR {XOR(a, b)} · 반가산기 {half_adder(a, b)}")
    print("100 + 55 =", ripple_add(100, 55)[0], "· 200 + 100 =", ripple_add(200, 100)[:2], "(8비트를 넘음)")
    print("7 - 9 =", ripple_sub(7, 9)[0], "(2의 보수로 -2)")
