"""비밀 찾기: 코드와 설정 파일에 키 · 비밀번호가 들어 있지 않은지 훑어봅니다 (커밋 전에)."""
from __future__ import annotations

import contextlib
import re
from pathlib import Path

RULES = {
    "AWS 접근 키": r"AKIA[0-9A-Z]{16}",
    "API 키 (sk-…)": r"sk-[A-Za-z0-9_-]{20,}",
    "GitHub 토큰": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "개인 키 파일": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "코드 속 비밀번호": r"(?i)(password|passwd|secret)\s*[=:]\s*['\"][^'\"]{6,}['\"]",
}
SKIP = {".git", ".venv", "__pycache__", "node_modules"}


def mask(text: str) -> str:
    return text[:4] + "…" + "*" * 6 if len(text) > 8 else "*" * len(text)


def scan_text(text: str, name: str = "<텍스트>") -> list[tuple[str, int, str, str]]:
    """[(파일, 줄 번호, 규칙, 가린 값)]. 찾은 값은 절대 그대로 출력하지 않습니다."""
    found = []
    for no, line in enumerate(text.splitlines(), 1):
        for rule, pat in RULES.items():
            for m in re.finditer(pat, line):
                found.append((name, no, rule, mask(m.group(0))))
    return found


def scan_path(root: Path) -> list[tuple[str, int, str, str]]:
    found = []
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not SKIP & set(p.parts) and p.stat().st_size < 1_000_000:
            with contextlib.suppress(UnicodeDecodeError):          # 그림 같은 이진 파일은 건너뜀
                found += scan_text(p.read_text(encoding="utf-8"), str(p.relative_to(root)))
    return found
