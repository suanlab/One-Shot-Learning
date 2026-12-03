"""새 편 폴더를 템플릿으로 만듭니다.

사용법:
    uv run scripts/new_episode.py 01 computer-intro "컴퓨터 개론 한번에 끝내기" --stage 1 \
        --chapters "컴퓨터란 무엇인가, 정보의 표현, 하드웨어"

챕터 이름을 주면 표지의 챕터 목록, 목차, 챕터 셀, README의 챕터 표가 한 번에 만들어집니다.

만들어지는 것:
    episodes/01-computer-intro/
        README.md          편 소개, 학습 목표, 링크
        notebook.ipynb     강의 노트북 (템플릿에서 생성)
        project/           실습 프로젝트 코드
        data/              실습 데이터 (작은 파일만, 큰 파일은 다운로드 링크)
        slides/            슬라이드 PDF
        requirements.txt   이 편에서 쓰는 패키지 (버전 고정)
"""
import argparse
import copy
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STAGES = {
    1: "1단계 · 컴퓨터·프로그래밍 기초",
    2: "2단계 · 컴퓨터 과학 핵심",
    3: "3단계 · 웹·DB·클라우드·데이터 엔지니어링",
    4: "4단계 · AI 수학·데이터 과학",
    5: "5단계 · 머신러닝",
    6: "6단계 · 딥러닝",
    7: "7단계 · AI 응용 분야",
    8: "8단계 · LLM과 에이전트",
    9: "9단계 · 최신 연구",
}

README = """# #{ep} {title}

> {stage} · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/{slug}/notebook.ipynb)
- 슬라이드: [slides/](slides/)

## 이 강의에서 만들 것

## 학습 목표

## 선수 지식

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
{chapter_rows}"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ep", help="두 자리 편 번호, 예: 01")
    p.add_argument("name", help="영문 폴더 이름, 예: computer-intro")
    p.add_argument("title", help="한글 제목. 반드시 「~ 한번에 끝내기」로 끝납니다. 예: 컴퓨터 개론 한번에 끝내기")
    p.add_argument("--stage", type=int, required=True, choices=STAGES)
    p.add_argument("--prev", default="없음")
    p.add_argument("--next", default="")
    p.add_argument("--chapters", default="", help="쉼표로 구분한 챕터 이름. 예: \"컴퓨터란 무엇인가, 정보의 표현\"")
    a = p.parse_args()

    if not a.title.endswith("한번에 끝내기"):
        raise SystemExit("제목은 「~ 한번에 끝내기」로 끝나야 합니다")
    ep = a.ep.zfill(2)
    slug = f"{ep}-{a.name}"
    target = ROOT / "episodes" / slug
    if target.exists():
        raise SystemExit(f"이미 있습니다: {target}")
    chapters = [c.strip() for c in a.chapters.split(",") if c.strip()] or ["챕터 1", "챕터 2", "챕터 3"]
    sv_version = re.search(r'__version__ = "([^"]+)"', (ROOT / "suanviz.py").read_text(encoding="utf-8")).group(1)

    for sub in ("project", "data", "slides"):
        (target / sub).mkdir(parents=True)
        (target / sub / ".gitkeep").touch()

    chips = chapters + ["실습 프로젝트", "정리"]
    toc = (["| 오프닝: 결과물 미리 보기 | 3분 |"] + [f"| {c} |  |" for c in chapters]
           + ["| 실습 프로젝트 |  |", "| AI가 만든 코드 검증하기 |  |", "| 정리와 다음 편 예고 | 5분 |"])
    values = {
        "{{EP}}": ep,
        "{{TITLE}}": a.title,
        "{{STAGE}}": STAGES[a.stage],
        "{{SLUG}}": slug,
        "{{PREV}}": a.prev,
        "{{NEXT}}": a.next,
        "{{SV_VERSION}}": sv_version,
        "{{CHAPTER_CHIPS}}": json.dumps(chips, ensure_ascii=False),
        "{{TOC_ROWS}}": "\n".join(toc),
    }
    nb = json.loads((ROOT / "templates" / "notebook_template.ipynb").read_text(encoding="utf-8"))

    # 「chapter-template」 태그가 붙은 셀 묶음을 챕터 수만큼 복제합니다
    tagged = [i for i, c in enumerate(nb["cells"]) if "chapter-template" in c.get("metadata", {}).get("tags", [])]
    block = [nb["cells"][i] for i in tagged]
    expanded = []
    for n, name in enumerate(chapters, 1):
        for cell in block:
            c = copy.deepcopy(cell)
            src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            c["source"] = src.replace("{{CHAPTER_TITLE}}", name).replace("{{CHAPTER_N}}", str(n))
            c["metadata"]["tags"] = [t for t in c["metadata"]["tags"] if t != "chapter-template"]
            c.pop("id", None)
            expanded.append(c)
    nb["cells"] = nb["cells"][:tagged[0]] + expanded + nb["cells"][tagged[-1] + 1:]

    for cell in nb["cells"]:
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        for k, v in values.items():
            src = src.replace(k, v)
        cell["source"] = src
    import uuid
    for cell in nb["cells"]:
        cell.setdefault("id", uuid.uuid4().hex[:8])
    (target / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

    (target / "README.md").write_text(
        README.format(ep=ep, title=a.title, stage=STAGES[a.stage], slug=slug,
                      chapter_rows="\n".join(f"| {c} | |" for c in chapters) + "\n"), encoding="utf-8"
    )
    (target / "requirements.txt").write_text("# 이 편에서 쓰는 패키지 (녹화 시점 버전으로 고정)\n", encoding="utf-8")
    print(f"만들었습니다: {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
