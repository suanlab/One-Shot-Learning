"""노트북과 마크다운 문서를 Colab·GitHub 표시 규칙에 맞게 정리합니다.

규칙
1. `#`, `##` 제목은 항상 새 마크다운 셀의 첫 줄에서 시작합니다.
   (Colab은 셀 단위로 목차와 접기를 만들기 때문입니다.)
   제목 바로 앞의 `<!-- chapter: N -->` 같은 주석은 제목 다음 줄로 옮깁니다.
2. `0~9`처럼 붙여 쓴 물결표는 `0 ~ 9`로 띄어 씁니다.
   (Colab과 GitHub는 한 줄에 물결표가 두 개 있으면 그 사이를 취소선으로 표시합니다.)
   코드 셀, 코드 블록, 인라인 코드 안은 바꾸지 않습니다.
3. (episodes, templates) 그림만 그리는 코드 셀(suanviz 부품, Matplotlib 애니메이션, HTML 그림)은
   코드를 감춥니다: 첫 줄 `#@title 이름 { display-mode: "form" }`, 메타데이터 cellView=form,
   jupyter.source_hidden, hide-input 태그. 개념을 설명하는 코드는 대상이 아닙니다.
4. (episodes) 첫 셀은 `sv.title_card` 표지여야 합니다. 이 규칙은 자동으로 고치지 않고 알리기만 합니다.
5. (episodes, templates) 노트북 안에 슬라이드(`sv.slides`, `sv.slide`)를 넣지 않습니다.
6. (episodes, templates) 연습문제(「## 연습문제」)를 넣지 않습니다.
   이론은 셀마다 내용 블록(`sv.block`) 하나로 씁니다. 알리기만 합니다.

사용법
    uv run scripts/colab_format.py episodes templates README.md docs   # 고치기
    uv run scripts/colab_format.py --check episodes templates          # 검사만 (CI)
"""
import argparse
import json
import re
import sys
import uuid
from pathlib import Path

HEADING = re.compile(r"^#{1,2} \S")
COMMENT = re.compile(r"^<!--.*-->\s*$")
TILDE = re.compile(r"(?<=[^\s~])~(?=[^\s~])")
INLINE_CODE = re.compile(r"(`[^`]*`)")
VISUAL = re.compile(r"\bsv\.(title_card|logo|block|timeline|loop|pipeline|stack|sequence|bars|cards|hash_compare|"
                    r"agent_loop|mcp_a2a)\(|FuncAnimation\(|\bHTML\(")


def space_tildes(text: str) -> str:
    out, in_fence = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        parts = INLINE_CODE.split(line)
        out.append("".join(p if p.startswith("`") else TILDE.sub(" ~ ", p) for p in parts))
    return "\n".join(out)


def split_markdown(source: str) -> list[str]:
    """제목(#, ##)마다 새 셀이 시작되도록 나눕니다."""
    lines = source.split("\n")
    cells, current, pending_comments, in_fence = [], [], [], False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and COMMENT.match(line):
            pending_comments.append(line)
            continue
        if not in_fence and HEADING.match(line):
            if any(l.strip() for l in current):
                cells.append(current)
            current = [line, *pending_comments]
            pending_comments = []
            continue
        current.extend(pending_comments)
        pending_comments = []
        current.append(line)
    current.extend(pending_comments)
    if any(l.strip() for l in current):
        cells.append(current)
    return ["\n".join(c).strip("\n") for c in cells]


def hide_visual(cell: dict, src: str) -> tuple[dict, str]:
    """그림 셀이면 코드를 감추는 표시를 붙입니다."""
    if not VISUAL.search(src):
        return cell, src
    if not src.startswith("#@title"):
        src = '#@title 그림 { display-mode: "form" }\n' + src
    md = json.loads(json.dumps(cell.get("metadata", {})))
    md["cellView"] = "form"
    md.setdefault("jupyter", {})["source_hidden"] = True
    if "hide-input" not in md.setdefault("tags", []):
        md["tags"].append("hide-input")
    return {**cell, "metadata": md, "source": src}, src


ERRORS: list[str] = []


def format_notebook(path: Path, check: bool) -> bool:
    nb = json.loads(path.read_text(encoding="utf-8"))
    parts = path.parts
    strict = "episodes" in parts or "templates" in parts
    if "episodes" in parts:
        first = nb["cells"][0] if nb["cells"] else {}
        fsrc = "".join(first.get("source", ""))
        if first.get("cell_type") != "code" or "sv.title_card" not in fsrc:
            ERRORS.append(f"{path}: 첫 셀이 sv.title_card 표지가 아닙니다")
    new_cells = []
    meta_changed = False
    for cell in nb["cells"]:
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if strict and cell["cell_type"] == "markdown" and re.match(r"\s*#+\s*연습\s*문제", src):
            ERRORS.append(f"{path}: 연습문제 칸이 있습니다. 연습문제는 넣지 않습니다")
        if cell["cell_type"] != "markdown":
            if "id" not in cell:
                cell = {**cell, "id": uuid.uuid4().hex[:8]}
            if strict and cell["cell_type"] == "code" and re.search(r"\bsv\.slides?\(", src):
                ERRORS.append(f"{path}: 노트북 안에 슬라이드(sv.slides / sv.slide)가 있습니다. 셀마다 sv.block 하나로 쓰세요")
            if strict and cell["cell_type"] == "code":
                new, nsrc = hide_visual(cell, src)
                if new is not cell and (nsrc != src or new.get("metadata") != cell.get("metadata")):
                    meta_changed = True
                cell = new
            new_cells.append(cell)
            continue
        for k, part in enumerate(split_markdown(space_tildes(src))):
            c = dict(cell)
            if k > 0 or "id" not in c:
                c["id"] = uuid.uuid4().hex[:8]   # 나뉜 셀에는 새 id
            c["source"] = part
            new_cells.append(c)
    changed = (meta_changed
               or ["".join(c.get("source", "")) for c in nb["cells"]] != ["".join(c.get("source", "")) for c in new_cells]
               or any("id" not in c for c in nb["cells"]))
    if changed and not check:
        nb["cells"] = new_cells
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return changed


def format_markdown(path: Path, check: bool) -> bool:
    src = path.read_text(encoding="utf-8")
    new = space_tildes(src)
    if new != src and not check:
        path.write_text(new, encoding="utf-8")
    return new != src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--check", action="store_true", help="고치지 않고 규칙 위반만 알립니다")
    a = ap.parse_args()

    files = []
    for p in map(Path, a.paths):
        files += sorted(p.rglob("*")) if p.is_dir() else [p]
    bad = []
    for f in files:
        if f.suffix == ".ipynb" and ".ipynb_checkpoints" not in f.parts:
            if format_notebook(f, a.check):
                bad.append(f)
        elif f.suffix == ".md":
            if format_markdown(f, a.check):
                bad.append(f)
    for f in bad:
        print(("규칙 위반: " if a.check else "정리함: ") + str(f))
    for e in ERRORS:
        print("규칙 위반: " + e)
    if (a.check and bad) or ERRORS:
        sys.exit(1)


if __name__ == "__main__":
    main()
