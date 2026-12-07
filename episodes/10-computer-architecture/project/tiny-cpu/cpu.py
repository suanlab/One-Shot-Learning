"""8비트 CPU 시뮬레이터 (#10 컴퓨터 구조 한번에 끝내기)

레지스터 4개(R0 ~ R3), 데이터 메모리 16칸, 명령어 11개짜리 작은 CPU입니다.
명령어 하나는 16비트: [명령 4비트][레지스터 2비트][레지스터 2비트][값 · 주소 8비트]
"""
from logic import ripple_add, ripple_sub

OPS = {  # 이름: (번호, 피연산자 모양)
    "HALT": (0x0, ""),     # 멈춤
    "SET": (0x1, "ri"),    # r = 값
    "LOAD": (0x2, "rm"),   # r = 메모리[주소]
    "STORE": (0x3, "rm"),  # 메모리[주소] = r
    "ADD": (0x4, "rr"),    # r = r + s
    "SUB": (0x5, "rr"),    # r = r - s
    "MOV": (0x6, "rr"),    # r = s
    "JMP": (0x7, "l"),     # 무조건 건너뛰기
    "JZ": (0x8, "l"),      # 직전 결과가 0이면 건너뛰기
    "JNZ": (0x9, "l"),     # 직전 결과가 0이 아니면 건너뛰기
    "OUT": (0xA, "r"),     # r 값을 출력
}
NAMES = {v[0]: k for k, v in OPS.items()}
REGS = ["R0", "R1", "R2", "R3"]


def _reg(t):
    t = t.strip().upper()
    if t not in REGS:
        raise ValueError(f"레지스터가 아님: {t}")
    return REGS.index(t)


def _num(t):
    t = t.strip().strip("[]")
    return int(t, 0) & 0xFF


def assemble(src):
    """어셈블리 글 → (기계어 목록, 줄 목록). 줄 목록은 (주소, 원래 명령) 입니다."""
    lines, labels = [], {}
    for raw in src.splitlines():
        text = raw.split(";")[0].strip()
        if not text:
            continue
        while ":" in text:
            label, text = text.split(":", 1)
            labels[label.strip()] = len(lines)
            text = text.strip()
        if text:
            lines.append(text)
    code = []
    for text in lines:
        name, _, rest = text.partition(" ")
        name = name.upper()
        if name not in OPS:
            raise ValueError(f"모르는 명령: {name}")
        op, shape = OPS[name]
        args = [a.strip() for a in rest.split(",")] if rest.strip() else []
        r = s = v = 0
        if shape == "ri":
            r, v = _reg(args[0]), _num(args[1])
        elif shape == "rm":
            r, v = _reg(args[0]), _num(args[1])
        elif shape == "rr":
            r, s = _reg(args[0]), _reg(args[1])
        elif shape == "r":
            r = _reg(args[0])
        elif shape == "l":
            v = labels[args[0]] if args[0] in labels else _num(args[0])
        code.append(op << 12 | r << 10 | s << 8 | v)
    return code, [(i, t) for i, t in enumerate(lines)]


def decode(word):
    """16비트 기계어 → (명령 이름, r, s, 값)"""
    return NAMES[word >> 12], (word >> 10) & 3, (word >> 8) & 3, word & 0xFF


def disasm(word):
    name, r, s, v = decode(word)
    shape = OPS[name][1]
    return {"": name, "ri": f"{name} {REGS[r]}, {v}", "rm": f"{name} {REGS[r]}, [{v}]",
            "rr": f"{name} {REGS[r]}, {REGS[s]}", "r": f"{name} {REGS[r]}", "l": f"{name} {v}"}[shape]


def bits(word):
    b = f"{word:016b}"
    return f"{b[:4]} {b[4:6]} {b[6:8]} {b[8:]}"


class CPU:
    def __init__(self, code, memory=None):
        self.code = list(code)
        self.mem = list(memory or []) + [0] * (16 - len(memory or []))
        self.reg = [0, 0, 0, 0]
        self.pc = 0
        self.flags = {"Z": 0, "C": 0}
        self.out = []
        self.halted = False
        self.cycles = 0

    def state(self):
        return dict(pc=self.pc, reg=list(self.reg), mem=list(self.mem), flags=dict(self.flags), out=list(self.out))

    def step(self):
        """명령어 하나를 인출 → 해석 → 실행합니다. 무엇을 했는지 기록을 돌려줍니다."""
        if self.halted:
            return None
        pc = self.pc
        word = self.code[pc]                  # ① 인출: PC가 가리키는 명령을 가져옴
        self.pc += 1                          #    PC는 다음 명령으로
        name, r, s, v = decode(word)          # ② 해석: 무슨 명령인지 나눠 읽음
        note = ""                             # ③ 실행
        if name == "HALT":
            self.halted = True
            note = "멈춤"
        elif name == "SET":
            self.reg[r] = v
            note = f"{REGS[r]} ← {v}"
        elif name == "LOAD":
            self.reg[r] = self.mem[v & 15]
            note = f"{REGS[r]} ← 메모리[{v}] = {self.reg[r]}"
        elif name == "STORE":
            self.mem[v & 15] = self.reg[r]
            note = f"메모리[{v}] ← {REGS[r]} = {self.reg[r]}"
        elif name in ("ADD", "SUB"):
            a, b = self.reg[r], self.reg[s]
            res, c = (ripple_add(a, b)[:2] if name == "ADD" else ripple_sub(a, b))
            self.reg[r] = res
            self.flags = {"Z": int(res == 0), "C": c}
            note = f"{REGS[r]} ← {a} {'+' if name == 'ADD' else '-'} {b} = {res}"
        elif name == "MOV":
            self.reg[r] = self.reg[s]
            note = f"{REGS[r]} ← {REGS[s]} = {self.reg[r]}"
        elif name == "JMP" or (name == "JZ" and self.flags["Z"]) or (name == "JNZ" and not self.flags["Z"]):
            self.pc = v
            note = f"{v}번 명령으로 건너뜀"
        elif name in ("JZ", "JNZ"):
            note = "조건이 안 맞아 그대로 다음 명령"
        elif name == "OUT":
            self.out.append(self.reg[r])
            note = f"출력 {self.reg[r]}"
        self.cycles += 1
        return dict(addr=pc, word=word, asm=disasm(word), note=note, **self.state())

    def run(self, limit=1000):
        trace = []
        while not self.halted and len(trace) < limit:
            trace.append(self.step())
        return trace


PROGRAMS = {
    "sum": """
        ; 1 + 2 + ... + 5 를 계산해 메모리 15번에 저장
        SET R0, 0        ; R0 = 합
        SET R1, 5        ; R1 = n
        SET R2, 1        ; R2 = 1 (빼는 값)
loop:   ADD R0, R1       ; 합 += n
        SUB R1, R2       ; n -= 1
        JNZ loop         ; n이 0이 아니면 반복
        STORE R0, [15]
        OUT R0
        HALT
""",
    "fib": """
        ; 피보나치 수를 10개 출력
        SET R0, 0        ; a
        SET R1, 1        ; b
        SET R2, 10       ; 남은 개수
        SET R3, 1
loop:   OUT R0
        MOV R3, R0       ; 잠깐 보관: t = a
        ADD R3, R1       ; t = a + b
        MOV R0, R1       ; a = b
        MOV R1, R3       ; b = t
        SET R3, 1
        SUB R2, R3       ; 남은 개수 -= 1
        JNZ loop
        HALT
""",
    "mul": """
        ; 메모리 0번 × 1번 (곱셈 명령이 없으니 덧셈을 반복)
        LOAD R1, [0]     ; 곱해지는 수
        LOAD R2, [1]     ; 곱하는 수 (반복 횟수)
        SET R0, 0
        SET R3, 1
loop:   ADD R0, R1
        SUB R2, R3
        JNZ loop
        STORE R0, [2]
        OUT R0
        HALT
""",
}
