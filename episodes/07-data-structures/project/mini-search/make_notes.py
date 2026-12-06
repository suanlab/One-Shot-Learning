"""강의 노트(#01 ~ #06 노트북)에서 설명 셀만 뽑아 data/notes.json을 만듭니다.

    uv run make_notes.py          # 저장소 안이면 로컬 노트북, 아니면 GitHub에서 받습니다

이미 만들어 둔 data/notes.json이 있으니 보통은 실행하지 않아도 됩니다.
"""
import ast
import json
import re
import urllib.request
from pathlib import Path

EPISODES = [
    ("01-computer-intro", "#01 컴퓨터 개론"),
    ("02-dev-environment", "#02 개발 환경"),
    ("03-python", "#03 파이썬"),
    ("04-git-github", "#04 Git · GitHub"),
    ("05-python-game", "#05 파이썬 게임 만들기"),
    ("06-c-language", "#06 C 언어"),
]
RAW = "https://raw.githubusercontent.com/suanlab/One-Shot-Learning/main/episodes/{}/notebook.ipynb"
HERE = Path(__file__).resolve().parent
SKIP = {"표지", "환경 설정", "목차", "선수 지식", "참고 자료", "다음 편 예고"}


def load(slug):
    local = HERE.parents[2] / slug / "notebook.ipynb"
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    with urllib.request.urlopen(RAW.format(slug), timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def plain(md):
    md = re.sub(r"<!--.*?-->", " ", md, flags=re.S)
    md = re.sub(r"</?[a-zA-Z][^>]*>", " ", md)               # HTML 태그
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)          # 그림
    md = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", md)       # 링크는 글자만
    md = re.sub(r"[#>*`|_]+", " ", md)
    return re.sub(r"\s+", " ", md).strip()


def strings(src):
    """sv.block(...) 셀에서 화면에 보이는 글자(문자열)만 모읍니다."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""
    out = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return plain(" ".join(s for s in out if not s.startswith(("http", "#")) and len(s) > 1))


def main():
    docs = []
    for slug, ep in EPISODES:
        nb = load(slug)
        for c in nb["cells"]:
            src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            if c["cell_type"] == "markdown":
                m = re.match(r"\s*#{1,3}\s+(.+)", src)
                if not m:
                    continue
                title, text = m.group(1).strip(), plain(src[m.end():])
            elif src.startswith("#@title") and "sv.block(" in src:
                title = re.match(r"#@title\s+(.+?)\s*\{", src).group(1).strip()
                text = strings(src)
            else:
                continue
            if title in SKIP or len(text) < 20:
                continue
            docs.append(dict(id=len(docs), ep=ep, title=title, text=text))
    out = HERE / "data" / "notes.json"
    out.write_text(json.dumps(docs, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"노트 {len(docs)}개 → {out.relative_to(HERE)} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
