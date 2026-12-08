# gradebook: 테스트로 지키는 리팩터링

「#13 소프트웨어 공학 한번에 끝내기」의 실습 프로젝트입니다. 동작은 하지만 고치기 어려운 성적표 스크립트(`before/report.py`)를, 테스트 15개가 지키는 작은 프로젝트로 바꿨습니다.

| 파일 | 하는 일 |
| --- | --- |
| `before/report.py` | 리팩터링 전 코드 (비교용, 고치지 않음) |
| `gradebook.py` | `Student` · `letter_grade` · `ranking` · `class_average` · `report` |
| `tests/test_gradebook.py` | 테스트 15개 (경계값 · 범위 밖 · 빈 반 · 정렬) |
| `main.py` | 명령줄 실행, `-v`면 DEBUG 로그 |
| `data/scores.csv` | 학생 8명의 세 과목 점수 |
| `pyproject.toml` | ruff · pytest 설정, dev 의존성 |
| `ci.yml` | GitHub Actions 예시 (저장소 루트의 `.github/workflows/`에 두면 동작) |

## 실행
```bash
uv sync --group dev                 # pytest · ruff · coverage
uv run pytest                       # 테스트 15개
uv run ruff check .                 # 린터
uv run main.py data/scores.csv -v   # 성적표 + 로그
uv run python before/report.py data/scores.csv   # 리팩터링 전과 비교
uv run coverage run -m pytest && uv run coverage report -m
```

## 리팩터링하다 찾은 버그
| 버그 | 전 | 후 |
| --- | --- | --- |
| 평균 90점이 B | `if a > 90` (초과) | `>=` (이상), 경계값 테스트로 고정 |
| 학생이 없으면 오류 | `tot / len(res)` → ZeroDivisionError | 빈 반이면 0.0, 테스트로 고정 |

버그 수정은 동작을 바꾸는 변경이므로 리팩터링과 따로 커밋합니다.

## 더 해 보기
「과목마다 가중치를 다르게」 요구사항을 받았다고 하고, 테스트를 먼저 쓴 뒤 구현해 보세요.
