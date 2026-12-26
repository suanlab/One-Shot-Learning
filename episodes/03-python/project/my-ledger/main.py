"""내 가계부: ledger.csv를 읽어 항목별 지출 합계를 막대와 함께 보여 줍니다.

실행: uv run main.py  (또는 python main.py)
#03 파이썬 한번에 끝내기 · ⓒ 2027 SuanLab · All Rights Reserved
"""
import csv
from dataclasses import dataclass


@dataclass
class Entry:
    date: str
    category: str
    item: str
    amount: int


def read_ledger(path):
    """CSV를 읽어 Entry 목록으로. 금액이 숫자가 아니면 건너뜀"""
    entries = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            try:
                amount = int(row["amount"])
            except ValueError:
                print(f"{n}번째 줄 건너뜀: 금액 {row['amount']!r}")
                continue
            entries.append(Entry(row["date"], row["category"], row["item"], amount))
    return entries


def summarize(entries):
    """항목(category)별 합계를 큰 순서로 돌려줍니다."""
    totals = {}
    for e in entries:
        totals[e.category] = totals.get(e.category, 0) + e.amount
    return sorted(totals.items(), key=lambda kv: kv[1], reverse=True)


def show(summary):
    grand = sum(won for _, won in summary)
    for category, won in summary:
        bar = "█" * round(won / grand * 30)
        print(f"{category:<4} {won:>8,}원  {bar} {won / grand:.0%}")
    print(f"{'합계':<4} {grand:>8,}원")


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "ledger.csv"
    show(summarize(read_ledger(path)))
