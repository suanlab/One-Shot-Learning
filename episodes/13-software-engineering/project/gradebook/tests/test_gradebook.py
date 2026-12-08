"""gradebook.py의 테스트 — uv run pytest"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gradebook import Student, class_average, count_grade, letter_grade, parse_rows, ranking, report  # noqa: E402


@pytest.mark.parametrize("score, grade", [
    (100, "A"), (90, "A"), (89.9, "B"), (80, "B"), (70, "C"), (60, "D"), (59.9, "F"), (0, "F"),
])
def test_letter_grade_boundaries(score, grade):
    assert letter_grade(score) == grade


@pytest.mark.parametrize("bad", [-1, 100.1])
def test_letter_grade_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        letter_grade(bad)


def test_student_total_and_average():
    s = Student("하늘", (90, 85, 80))
    assert s.total == 255
    assert s.average == 85.0
    assert s.grade == "B"


def test_parse_rows_skips_blank_lines():
    rows = [["하늘", "90", "80", "70"], [], ["  "], ["도윤", "100", "100", "100"]]
    assert [s.name for s in parse_rows(rows)] == ["하늘", "도윤"]


def test_ranking_is_by_average_then_name():
    a, b, c = Student("나", (80,)), Student("가", (80,)), Student("다", (95,))
    assert [s.name for s in ranking([a, b, c])] == ["다", "가", "나"]


def test_empty_class_does_not_crash():
    assert class_average([]) == 0.0
    assert count_grade([], "A") == 0
    assert "반 평균 0.0" in report([])


def test_report_contains_everyone():
    students = [Student("하늘", (90, 90, 90)), Student("도윤", (70, 75, 80))]
    text = report(students)
    assert text.index("하늘") < text.index("도윤")
    assert "A 학점 1명" in text
