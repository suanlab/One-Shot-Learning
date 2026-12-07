"""나만의 CPU 실행기 (#10 컴퓨터 구조 한번에 끝내기)

uv run main.py                 # 1 ~ 5의 합 프로그램을 한 명령씩 따라가며 실행
uv run main.py fib             # 피보나치 프로그램
uv run main.py mul --mem 6 7   # 메모리 0 · 1번에 6과 7을 넣고 곱셈 프로그램
uv run main.py my.asm          # 내가 쓴 어셈블리 파일
uv run main.py sum --asm       # 기계어(16비트)만 보기
"""
import argparse
from pathlib import Path

from cpu import CPU, PROGRAMS, assemble, bits


def main():
    p = argparse.ArgumentParser(description="8비트 CPU 시뮬레이터")
    p.add_argument("program", nargs="?", default="sum", help=f"내장 프로그램({', '.join(PROGRAMS)}) 또는 .asm 파일")
    p.add_argument("--mem", type=int, nargs="*", default=[], help="데이터 메모리 0번부터 넣을 값")
    p.add_argument("--asm", action="store_true", help="실행하지 않고 기계어만 보기")
    p.add_argument("--quiet", action="store_true", help="한 줄씩 따라가지 않고 결과만")
    a = p.parse_args()

    src = PROGRAMS.get(a.program) or Path(a.program).read_text(encoding="utf-8")
    code, lines = assemble(src)
    if a.asm:
        for (i, text), w in zip(lines, code):
            print(f"{i:>2}  {bits(w)}  {text}")
        return

    cpu = CPU(code, a.mem)
    trace = cpu.run()
    if not a.quiet:
        print(" PC  명령              R0  R1  R2  R3  Z  하는 일")
        for t in trace:
            r = t["reg"]
            print(f"{t['addr']:>3}  {t['asm']:<16} {r[0]:>3} {r[1]:>3} {r[2]:>3} {r[3]:>3}  {t['flags']['Z']}  {t['note']}")
    print(f"\n명령 {cpu.cycles}개 실행 · 출력 {cpu.out} · 메모리 {cpu.mem}")


if __name__ == "__main__":
    main()
