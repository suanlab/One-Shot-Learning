"""내 가계부: 잘못된 줄 건너뛰기 · 항목별 합계 · 정렬 순서를 확인합니다."""
from pathlib import Path

from main import Entry, read_ledger, show, summarize


def write(tmp_path, rows):
    p = tmp_path / "ledger.csv"
    p.write_text("date,category,item,amount\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def test_skips_bad_amount(tmp_path, capsys):
    p = write(tmp_path, ["2027-01-03,식비,점심,9000", "2027-01-04,카페,커피,사천오백", "2027-01-05,교통,버스,1500"])
    entries = read_ledger(p)
    assert [e.amount for e in entries] == [9000, 1500]
    assert "3번째 줄 건너뜀" in capsys.readouterr().out


def test_summarize_sorted_by_total():
    entries = [Entry("d", "카페", "커피", 4500), Entry("d", "식비", "점심", 9000), Entry("d", "카페", "케이크", 6500)]
    assert summarize(entries) == [("카페", 11000), ("식비", 9000)]


def test_real_ledger_file(capsys):
    summary = summarize(read_ledger(Path(__file__).resolve().parent.parent / "ledger.csv"))
    assert summary[0][0] == "식비"
    assert all(a >= b for (_, a), (_, b) in zip(summary, summary[1:]))
    show(summary)
    assert "합계" in capsys.readouterr().out
