"""비밀번호 저장: 하면 안 되는 방법과 해야 하는 방법"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

N, R, P = 2**14, 8, 1          # scrypt 비용: 클수록 느리고(= 공격자도 느리고) 메모리를 많이 씀


def weak_hash(password: str) -> str:
    """✘ 소금 없는 SHA-256: 빠르고, 같은 비밀번호는 같은 값 → 미리 계산한 표로 바로 뚫림"""
    return hashlib.sha256(password.encode()).hexdigest()


def hash_password(password: str) -> str:
    """✔ 사람마다 다른 소금 + 일부러 느린 scrypt. 결과에 방법 · 비용 · 소금을 함께 적어 둡니다."""
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P, dklen=32)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${N}${R}${P}${b64(salt)}${b64(key)}"


def verify_password(password: str, stored: str) -> bool:
    _, n, r, p, salt, key = stored.split("$")
    got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=32)
    return hmac.compare_digest(got, base64.b64decode(key))   # 걸린 시간으로 답을 짐작하지 못하게
