"""HTML 안의 저장소 사진 주소를 data: URI로 바꿉니다.

노트북은 사진을 GitHub 원본 주소(raw.githubusercontent.com/suanlab/One-Shot-Learning/main/...)로 불러옵니다.
Colab에서는 그대로 보이지만, 외부 이미지를 막는 곳(claude.ai 아티팩트 등)과 인터넷이 없는 곳에서는 깨집니다.
슬라이드 덱과 검토본을 만들 때 저장소에 있는 같은 파일을 HTML 안에 직접 넣어 어디서나 보이게 합니다.
"""
import base64
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = re.compile(r"https://raw\.githubusercontent\.com/suanlab/One-Shot-Learning/(?:main|v[\d.]+)/([\w./%-]+?\.(?:jpe?g|png|gif|webp|svg))")
MIME = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif", "webp": "image/webp", "svg": "image/svg+xml"}


def inline_images(html: str) -> str:
    cache: dict[str, str] = {}

    def rep(m: re.Match) -> str:
        rel = m.group(1)
        if rel not in cache:
            f = ROOT / rel
            if not f.is_file():
                cache[rel] = m.group(0)
            else:
                ext = f.suffix.lower().lstrip(".")
                cache[rel] = f"data:{MIME[ext]};base64," + base64.b64encode(f.read_bytes()).decode()
        return cache[rel]

    return RAW.sub(rep, html)
