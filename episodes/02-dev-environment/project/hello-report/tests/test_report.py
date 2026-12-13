"""hello-report: 리포트가 네 항목을 모두 보여 주는지 확인합니다."""
import pytest

pytest.importorskip("rich")
import main  # noqa: E402


def test_report_has_all_rows(capsys):
    main.main()
    out = capsys.readouterr().out
    for word in ("내 컴퓨터 리포트", "운영체제", "CPU 코어", "파이썬", "저장장치 남은 공간"):
        assert word in out
    assert "GB" in out
