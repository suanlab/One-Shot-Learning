"""녹화 스크립트를 음성용 글로 바꾸는 규칙(scripts/make_voice.py)을 확인합니다."""
import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_voice as mv  # noqa: E402

SCRIPT = """# #07 자료구조 한번에 끝내기 — 녹화 스크립트

머리말은 읽지 않습니다.

## 오프닝

### [1] 표지

【표지에서 2 ~ 3초 멈춤】

안녕하세요. 원샷 러닝(One-Shot Learning)의 `#07` 편입니다.
둘째 문단은 **0 ~ 9**까지, 컴퓨터 · 프로그래밍 「기초」입니다. 【여기서 클릭】 오차는 ± 3%p, 정확도는 95%입니다.

## 챕터 제목도 읽지 않습니다

### [2] 동작만 있는 장

【그림만 보여 줌】
"""


def test_parse_keeps_slide_numbers_and_drops_stage_directions():
    episode, slides = mv.parse_script(SCRIPT)
    assert episode == "07"
    assert [(n, title) for n, title, _ in slides] == [(1, "표지"), (2, "동작만 있는 장")]
    assert slides[1][2] == []
    assert all("【" not in p for p in slides[0][2])


def test_speakable_turns_symbols_into_words():
    _, slides = mv.parse_script(SCRIPT)
    text = mv.speakable(slides[0][2])
    assert "원샷 러닝의 7번 편입니다." in text
    assert "0에서 9까지, 컴퓨터, 프로그래밍 기초입니다." in text
    assert "플러스 마이너스 3 퍼센트포인트" in text and "95 퍼센트" in text
    for ch in "【】`*「」·~%":
        assert ch not in text


def test_chunks_respect_server_limits():
    long_sentence = "가나다라마, " * 60 + "끝."
    text = " ".join(["짧은 문장입니다."] * 150) + " " + long_sentence
    parts = mv.chunks(text)
    assert len(parts) > 1
    assert all(len(p) <= mv.MAX_TEXT for p in parts)
    for p in parts:
        assert all(len(s) <= mv.MAX_SENTENCE for s in mv._sentences(p))
    assert mv.chunks("한 문장입니다. 두 문장입니다.") == ["한 문장입니다. 두 문장입니다."]


def test_join_wav_adds_durations(tmp_path):
    def tone(seconds):
        b = io.BytesIO()
        with wave.open(b, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\0\0" * int(8000 * seconds))
        return b.getvalue()

    duration = mv.join_wav([tone(0.5), tone(0.25)], tmp_path / "out.wav")
    assert abs(duration - 0.75) < 1e-6
    with wave.open(str(tmp_path / "out.wav")) as w:
        assert w.getnframes() == 6000


def test_parse_ranges():
    assert mv.parse_ranges("1-3,7") == {1, 2, 3, 7}
