# 카페 매출 리포트 (cafe-report)

「pandas 한번에 끝내기」 실습 프로젝트입니다. 가상의 카페 체인(가게 5곳 · 메뉴 10개)의 6개월 주문 기록 12,060건을 읽어 **정제 → 결합 → 분석 → 리포트**까지 pandas로 만듭니다. 기록에는 중복 · 결제 표기 흔들림 · 수량 이상값 · 빈 메뉴가 일부러 섞여 있습니다.

```bash
uv sync --group dev
uv run pytest -q             # 정제 · 분석 결과가 손으로 센 값과 맞는지 검사
uv run main.py clean         # 무엇을 몇 개 고쳤나
uv run main.py stats         # 가게별 · 메뉴 · 월별 · 요일 · 회원 분석 표
uv run main.py report        # out/report.md · out/charts.png
```

| 파일 | 내용 | 쓰는 pandas |
| --- | --- | --- |
| `cafe/load.py` | CSV 읽기 | `read_csv(parse_dates, dtype)` |
| `cafe/clean.py` | 중복 · 표기 · 이상값 · 결측 정제, 가게 · 메뉴 붙이기 | `drop_duplicates` · `str` · `between` · `merge` · `assign` · `dt` |
| `cafe/analyze.py` | 가게별 · 메뉴 · 월별 · 시간대 · 요일 · 회원 분석 | `groupby().agg` · `pivot_table` · `resample` |
| `cafe/report.py` | 그래프와 마크다운 리포트 | `plot` · `to_markdown` |
| `cafe/make_data.py` | 실습 데이터 만들기 (`python -m cafe.make_data`) | |
| `data/*.csv` | 주문 · 가게 · 메뉴 (실습용으로 만든 가상의 데이터) | |

ⓒ 2027 SuanLab · 이수안컴퓨터연구소 | All Rights Reserved
