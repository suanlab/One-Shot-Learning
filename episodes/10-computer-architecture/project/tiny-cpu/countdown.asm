; 3, 2, 1을 출력하는 예제 — 내 프로그램을 이렇게 써서 uv run main.py countdown.asm
        SET R0, 3
        SET R1, 1
loop:   OUT R0
        SUB R0, R1
        JNZ loop
        HALT
