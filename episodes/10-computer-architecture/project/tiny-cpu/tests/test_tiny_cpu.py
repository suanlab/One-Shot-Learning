"""tiny-cpu: 논리 게이트로 만든 덧셈 · 뺄셈, 어셈블러와 CPU, 캐시 시뮬레이터를 확인합니다."""
from cache import col_major, row_major, simulate
from cpu import CPU, PROGRAMS, assemble
from logic import full_adder, ripple_add, ripple_sub


def test_full_adder_truth_table():
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                s, co = full_adder(a, b, c)
                assert 2 * co + s == a + b + c


def test_ripple_add_and_sub_match_python():
    for x, y in [(1, 2), (100, 27), (200, 100), (5, 9)]:
        assert ripple_add(x, y)[0] == (x + y) % 256
        assert ripple_sub(x, y)[0] == (x - y) % 256


def test_sum_program():
    code, _ = assemble(PROGRAMS["sum"])
    cpu = CPU(code)
    cpu.run()
    assert cpu.out == [15] and cpu.mem[15] == 15 and cpu.halted


def test_fib_program():
    code, _ = assemble(PROGRAMS["fib"])
    cpu = CPU(code)
    cpu.run()
    assert cpu.out == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]


def test_row_major_hits_more_than_col_major():
    hr, _ = simulate(row_major(32, 32))
    hc, _ = simulate(col_major(32, 32))
    assert hr == 1024 - 1024 // 8 and hr > hc
