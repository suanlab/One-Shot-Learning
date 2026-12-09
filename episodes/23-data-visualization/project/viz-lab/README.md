# 세계 데이터 리포트 (viz-lab)

「데이터 시각화 한번에 끝내기」 실습 프로젝트입니다. 한 번 정해 두고 모든 그래프에 쓰는 **나만의 스타일**, 「무엇을 보라는지」 말하는 **그래프 함수**, **거짓말하는 그래프와 고친 그래프**, 그리고 세계 142개 나라 55년치 데이터로 만든 **대화형 리포트(HTML 한 파일)**를 만듭니다.

```bash
uv sync --group dev
uv run pytest -q             # 막대 순서 · 강조색 · 축 · 대화형 그래프 구성 검사
uv run main.py facts         # 리포트에 넣을 숫자 요약
uv run main.py gallery       # 스타일을 입힌 그래프 · 거짓말과 고친 그래프 PNG → out/
uv run main.py report        # 대화형 리포트 → out/report.html (인터넷 없이 열림)
```

| 파일 | 내용 |
| --- | --- |
| `vizkit/style.py` | 한글 글꼴 · 색 팔레트 · 테두리와 격자 정리 · 강조색 |
| `vizkit/charts.py` | 정렬한 막대 · 끝에 이름 붙인 선 · 분포 비교 · 점 설명 · 작은 그래프 여러 개 |
| `vizkit/honest.py` | 세로축 자르기 · 넓이 부풀리기 · 기간 골라 보여 주기 (거짓말 ↔ 고친 그래프) |
| `vizkit/interactive.py` | Plotly 거품 애니메이션 · 선 · 상자 그림, HTML 리포트 묶기 |

자료: Gapminder (plotly.express.data에 들어 있는 1952 ~ 2007년 자료, CC BY 4.0).

ⓒ 2027 SuanLab · 이수안컴퓨터연구소 | All Rights Reserved
