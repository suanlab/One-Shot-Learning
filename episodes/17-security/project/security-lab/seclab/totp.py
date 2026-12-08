"""2단계 인증(OTP 앱)의 6자리 숫자: TOTP (RFC 6238)

서버와 휴대폰이 처음에 비밀 하나를 나눠 갖고(QR 코드), 이후에는 「지금 시각 ÷ 30초」를
그 비밀로 HMAC 해서 6자리를 만듭니다. 네트워크 없이도 둘이 같은 숫자를 얻습니다.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time


def new_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode()


def totp(secret: str, now: float | None = None, step: int = 30, digits: int = 6) -> str:
    counter = int((time.time() if now is None else now) // step)
    mac = hmac.new(base64.b32decode(secret), struct.pack(">Q", counter), hashlib.sha1).digest()
    off = mac[-1] & 0x0F                                       # 끝 4비트로 자를 곳을 정함
    code = (struct.unpack(">I", mac[off:off + 4])[0] & 0x7FFFFFFF) % 10**digits
    return f"{code:0{digits}d}"


def verify(secret: str, code: str, now: float | None = None, window: int = 1) -> bool:
    """시계가 조금 어긋나도 되게 앞뒤 30초까지 봐 줍니다."""
    now = time.time() if now is None else now
    return any(hmac.compare_digest(totp(secret, now + k * 30), code) for k in range(-window, window + 1))
