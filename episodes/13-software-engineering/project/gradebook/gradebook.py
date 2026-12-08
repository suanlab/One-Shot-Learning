"""성적표 만들기 (리팩터링 후) — #13 소프트웨어 공학 한번에 끝내기

before/report.py와 같은 일을 하지만, 작은 함수로 나누고 이름을 붙이고 타입을 적어
테스트할 수 있게 만들었습니다. 리팩터링하면서 테스트로 찾은 버그(90점이 B가 되던 문제,
학생이 없으면 0으로 나누던 문제)도 고쳤습니다.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

# 학점 기준: (이 점수 이상이면, 이 학점). 높은 점수부터.
GRADE_CUTOFFS: list[tuple[float, str]] = [(90, "A"), (80, "B"), (70, "C"), (60, "D")]
FAIL = "F"


@dataclass(frozen=True)
class Student:
    name: str
    scores: tuple[int, ...]

    @property
    def total(self) -> int:
        return sum(self.scores)

    @property
    def average(self) -> float:
        return round(float(mean(self.scores)), 1) if self.scores else 0.0

    @property
    def grade(self) -> str:
        return letter_grade(self.average)


def letter_grade(score: float) -> str:
    """평균 점수를 학점으로. 90점 「이상」이 A입니다."""
    if not 0 <= score <= 100:
        raise ValueError(f"점수는 0 ~ 100이어야 합니다: {score}")
    for cutoff, grade in GRADE_CUTOFFS:
        if score >= cutoff:
            return grade
    return FAIL


def parse_rows(rows: list[list[str]]) -> list[Student]:
    """CSV의 행(머리글 제외)을 Student 목록으로. 빈 줄은 건너뜁니다."""
    students = []
    for row in rows:
        if not row or not row[0].strip():
            continue
        name, *scores = row
        students.append(Student(name.strip(), tuple(int(s) for s in scores)))
    return students


def load(path: str | Path) -> list[Student]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return parse_rows(rows[1:])


def ranking(students: list[Student]) -> list[Student]:
    """평균이 높은 순서. 같으면 이름 순서로 (결과가 항상 같게)."""
    return sorted(students, key=lambda s: (-s.average, s.name))


def class_average(students: list[Student]) -> float:
    return round(float(mean(s.average for s in students)), 1) if students else 0.0


def count_grade(students: list[Student], grade: str) -> int:
    return sum(1 for s in students if s.grade == grade)


def report(students: list[Student]) -> str:
    lines = ["이름    총점  평균  학점"]
    for s in ranking(students):
        lines.append(f"{s.name:<5} {s.total:>5} {s.average:>5}  {s.grade}")
    lines.append(f"반 평균 {class_average(students)} · A 학점 {count_grade(students, 'A')}명")
    return "\n".join(lines)
