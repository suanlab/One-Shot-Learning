"""노트북에서 유튜브 설명란 초안(요약, 링크, 챕터 타임스탬프, 해시태그)을 만듭니다.

사용법:
    uv run scripts/youtube_meta.py episodes/01-computer-intro
    # 녹화 후: 챕터 시작 시각을 한 줄에 하나씩 적은 파일을 주면 타임스탬프를 채웁니다
    uv run scripts/youtube_meta.py episodes/01-computer-intro --times times.txt

times.txt 예 (챕터 순서대로, 「시각」 또는 「시각 챕터 이름」):
    0:00
    3:05
    15:40 정보의 표현

결과: episodes/NN-이름/youtube.md
챕터는 노트북의 `<!-- chapter: N -->` 표시가 붙은 `##` 제목에서 가져옵니다.
"""
import argparse
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/suanlab/One-Shot-Learning"


def chapters(nb):
    out = []
    for c in nb.cells:
        if c.cell_type != "markdown":
            continue
        m = re.search(r"<!--\s*chapter:\s*([^\s>]+)\s*-->", c.source)
        if m and c.source.startswith("## "):
            title = c.source.splitlines()[0][3:].strip()
            title = re.sub(r"^실습 프로젝트:\s*\{\{.*\}\}$", "실습 프로젝트", title)
            out.append((m.group(1), title))
    return out


def section(nb, heading):
    for c in nb.cells:
        if c.cell_type == "markdown" and c.source.startswith(f"## {heading}"):
            body = c.source.split("\n", 1)[1] if "\n" in c.source else ""
            return re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()
    return ""


def josa(word: str, pair: str = "을를") -> str:
    """받침이 있으면 앞 글자, 없으면 뒤 글자를 붙입니다. 예: 개론을, 파이썬을, 머신러닝을, 자료구조를"""
    ch = word[-1] if word else ""
    has = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0
    return word + (pair[0] if has or not ("가" <= ch <= "힣") and ch.isalnum() and ch.lower() in "lmnr" else pair[1])


def plain(md: str) -> str:
    md = re.sub(r"\*\*(.+?)\*\*", r"\1", md)
    md = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)
    md = re.sub(r"^\s*>\s?", "", md, flags=re.M)
    return re.sub(r"^\s*[-*]\s+", "", md, flags=re.M).strip()


def parse_times(path, n):
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    times = [l.split()[0] for l in lines]
    for t in times:
        if not re.fullmatch(r"(\d+:)?\d{1,2}:\d{2}", t):
            raise SystemExit(f"시각 형식이 잘못됐습니다: {t} (예: 3:05, 1:02:30)")
    if len(times) != n:
        print(f"주의: 챕터는 {n}개인데 시각은 {len(times)}개입니다. 앞에서부터 맞춥니다.")
    if times and times[0] not in ("0:00", "00:00"):
        print("주의: 유튜브 챕터는 첫 시각이 0:00이어야 표시됩니다.")
    return times


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", help="편 폴더 또는 노트북 경로")
    ap.add_argument("--times", help="챕터 시작 시각 파일")
    ap.add_argument("--tags", default="", help="쉼표로 구분한 해시태그 추가분")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()

    p = Path(a.episode).resolve()
    nb_path = p / "notebook.ipynb" if p.is_dir() else p
    folder = nb_path.parent
    nb = nbformat.read(nb_path, as_version=4)
    head = next(c.source.splitlines()[0][2:].strip() for c in nb.cells
                if c.cell_type == "markdown" and c.source.startswith("# "))
    ep, title = (head.split(" ", 1) + [""])[:2]
    topic = title.replace("한번에 끝내기", "").strip()
    rel = folder.relative_to(ROOT).as_posix()
    result = plain(section(nb, "이 강의에서 만들 것"))
    goals = plain(section(nb, "학습 목표")).replace("이 강의를 마치면 다음을 할 수 있습니다.", "").strip()
    nxt = plain(section(nb, "다음 편 예고")).split("\n")[0].split(":")[0].strip()
    chs = chapters(nb)
    times = parse_times(a.times, len(chs)) if a.times else ["0:00"] + ["?:??"] * (len(chs) - 1)
    ch_lines = "\n".join(f"{t} {name}" for t, (_, name) in zip(times, chs))
    tags = ["한번에끝내기", topic.replace(" ", ""), "이수안컴퓨터연구소", "OneShotLearning"]
    tags += [t.strip().replace(" ", "") for t in a.tags.split(",") if t.strip()]

    md = f"""# {head} · 유튜브 업로드 초안

## 제목
{title}

## 설명란
{josa(topic)} 한 영상에서 처음부터 끝까지 정리하는 「한번에 끝내기 · One-Shot Learning 2027」 {ep}편입니다.
{result}

이 강의를 마치면
{goals}

📘 실습 노트북(Colab): https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/{rel}/notebook.ipynb
💻 GitHub: {REPO}/tree/main/{rel}
🏠 SuanLab: https://suanlab.com
▶ 다음 편: {nxt or '(예정)'}

[챕터]
{ch_lines}

{' '.join('#' + t for t in dict.fromkeys(tags) if t)}

ⓒ 2027 SuanLab · 이수안컴퓨터연구소

## 고정 댓글
실습 노트북은 설명란의 Colab 링크에서 바로 실행할 수 있습니다. 막히는 곳은 몇 분 몇 초인지와 함께 댓글로 남겨 주세요.

## 확인할 것
- [ ] 챕터 시각 {len(chs)}개를 모두 채웠는가 (첫 시각은 0:00, 챕터마다 10초 이상)
- [ ] 제목이 「~ 한번에 끝내기」로 끝나는가
- [ ] 썸네일 A/B 두 장 (scripts/make_thumbnail.py)
"""
    out = Path(a.output) if a.output else folder / "youtube.md"
    out.write_text(md, encoding="utf-8")
    print(f"만들었습니다: {out} (챕터 {len(chs)}개)")


if __name__ == "__main__":
    main()
