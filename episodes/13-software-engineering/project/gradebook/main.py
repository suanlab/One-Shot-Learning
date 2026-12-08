"""성적표 실행기 — uv run main.py data/scores.csv"""
import argparse
import logging

from gradebook import load, report

log = logging.getLogger("gradebook")


def main() -> None:
    p = argparse.ArgumentParser(description="CSV 성적으로 성적표 만들기")
    p.add_argument("csv", nargs="?", default="data/scores.csv")
    p.add_argument("-v", "--verbose", action="store_true", help="진행 기록(로그) 보기")
    a = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s", datefmt="%H:%M:%S")
    log.info("읽는 중: %s", a.csv)
    students = load(a.csv)
    log.debug("학생 %d명", len(students))
    if not students:
        log.warning("학생이 없습니다")
    print(report(students))


if __name__ == "__main__":
    main()
