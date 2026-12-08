"""로그인 토큰: JWT와 같은 생각을 짧게 (머리.내용.서명)

내용은 누구나 읽을 수 있습니다(암호화가 아님). 서명은 비밀 키를 아는 서버만 만들 수 있어서,
내용을 한 글자라도 바꾸면 서명이 맞지 않습니다.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign(payload: dict, key: bytes, ttl: int = 3600, now: float | None = None) -> str:
    now = time.time() if now is None else now
    head = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = _b64(json.dumps({**payload, "exp": int(now + ttl)}, ensure_ascii=False).encode())
    sig = hmac.new(key, f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{_b64(sig)}"


def verify(token: str, key: bytes, now: float | None = None) -> dict:
    """맞으면 내용을, 아니면 ValueError. 서명을 먼저 확인하고, 그다음 만료를 봅니다."""
    try:
        head, body, sig = token.split(".")
    except ValueError:
        raise ValueError("모양이 틀림") from None
    if json.loads(_unb64(head)).get("alg") != "HS256":
        raise ValueError("허용하지 않는 알고리즘")          # 'none' 같은 꼼수를 막음
    want = hmac.new(key, f"{head}.{body}".encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(want, _unb64(sig)):
        raise ValueError("서명이 맞지 않음")
    data = json.loads(_unb64(body))
    if data["exp"] < (time.time() if now is None else now):
        raise ValueError("만료됨")
    return data
