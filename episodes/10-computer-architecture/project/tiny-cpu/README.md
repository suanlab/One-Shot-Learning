# tiny-cpu: 나만의 8비트 CPU

「#10 컴퓨터 구조 한번에 끝내기」의 실습 프로젝트입니다. 논리 게이트로 덧셈기를 만들고, 그 덧셈기를 ALU로 쓰는 작은 CPU에서 어셈블리 프로그램을 실행합니다.

| 파일 | 하는 일 |
| --- | --- |
| `logic.py` | AND · OR · NOT → XOR → 반가산기 → 전가산기 → 8비트 덧셈기 · 뺄셈기(2의 보수) |
| `cpu.py` | 레지스터 4개(R0 ~ R3), 데이터 메모리 16칸, 명령어 11개. 어셈블러 · 기계어 해석 · 인출-해석-실행 |
| `cache.py` | 캐시 시뮬레이터 (블록 · 세트 · LRU), 행 순서 vs 열 순서 읽기 |
| `main.py` | 명령줄 실행기 |
| `countdown.asm` | 직접 쓴 어셈블리 예제 |

## 실행
```bash
uv run main.py                 # 1 ~ 5의 합: 한 명령씩 따라가며
uv run main.py fib --quiet     # 피보나치 10개
uv run main.py mul --mem 6 7   # 메모리 0 · 1번에 6과 7을 넣고 곱셈
uv run main.py sum --asm       # 16비트 기계어 보기
uv run main.py countdown.asm   # 내가 쓴 프로그램
uv run logic.py                # 게이트로 만든 덧셈기 확인
uv run cache.py                # 캐시 적중률 비교
```

## 명령어
명령어 하나는 16비트 `[명령 4][레지스터 2][레지스터 2][값 · 주소 8]` 입니다.

| 명령 | 뜻 |
| --- | --- |
| `SET R, 값` | R = 값 |
| `LOAD R, [주소]` · `STORE R, [주소]` | 메모리에서 읽기 · 메모리에 쓰기 |
| `ADD R, S` · `SUB R, S` | R = R ± S (결과가 0이면 Z 플래그 = 1) |
| `MOV R, S` | R = S |
| `JMP 이름` · `JZ 이름` · `JNZ 이름` | 건너뛰기 (항상 · 0이면 · 0이 아니면) |
| `OUT R` · `HALT` | 출력 · 멈춤 |

ⓒ 2027 [SuanLab](https://suanlab.com) · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) | All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
