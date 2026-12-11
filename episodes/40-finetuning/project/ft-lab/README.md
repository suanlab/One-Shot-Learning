# ft-lab · 파인튜닝 실험실

「LLM 파인튜닝 한번에 끝내기」(#40)의 실습입니다. 글자 a ~ h로 된 짧은 낱말로 과제 여덟 가지(거꾸로 · 정렬 · 역정렬 · 첫글자 · 끝글자 · 앞둘 · 빼기 · 두번)를 아는 기본 모델(작은 GPT, 파라미터 약 34만 개)을 만들고, 처음 보는 과제(다음: 글자마다 알파벳 다음 글자 · 회전: 첫 글자를 맨 뒤로)를 전체 미세 조정과 LoRA로 가르쳐 새 과제 · 옛 과제 정답률을 비교합니다. PyTorch만 쓰고, LoRA와 양자화도 직접 구현했습니다. 과제는 실행할 때 만드는 가상 문제입니다.

```bash
uv sync --group dev
uv run pytest -q                       # 과제 정답 · LoRA 시작 출력 · 합치기 · 양자화 · 샘플링 (5개)
uv run main.py base                    # 기본 모델 사전 학습 → out/base.pt (CPU 1분 안팎)
uv run main.py finetune 다음 full       # 전체 미세 조정 → out/다음-full.pt
uv run main.py finetune 다음 lora 8     # LoRA 랭크 8 → out/다음-lora.pt (어댑터만)
uv run main.py ask 다음 lora bdge       # 미세 조정한 모델에게 묻기
uv run main.py report 다음 full         # 새 과제 · 옛 과제 여덟 가지 정답률 (잊어버림 확인)
```

| 파일 | 하는 일 |
| --- | --- |
| `tasks/data.py` | 옛 과제 여덟 가지 · 새 과제 둘 · 미세 조정용 고정 데이터 · 틀린 답 섞기 |
| `ftkit/model.py` · `chars.py` | 작은 GPT (KV 캐시) · 글자 단위 토크나이저 |
| `ftkit/train.py` | requires_grad가 켜진 파라미터만 학습 (전체 · 일부 · LoRA 공통) · 검증 손실 기록 |
| `ftkit/lora.py` | LoRALinear · 붙이기 · 끄기 · 어댑터 저장 / 불러오기 · 합치기 |
| `ftkit/quant.py` | 행마다 눈금을 정하는 b비트 가중치 양자화 |
| `ftkit/evaluate.py` | 과제별 정답률 · 옛 과제 평균 |
| `main.py` | base · finetune · ask · report |

GPU가 없어도 됩니다.
