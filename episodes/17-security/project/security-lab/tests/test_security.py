import time

import pytest

from seclab import attacks, passwords, scan, tokens, totp
from seclab.apps import SecureApp, VulnerableApp

KEY = b"test-key-only"


# ---------------------------------------------------------------- 공격: 구멍 난 앱은 뚫리고, 막은 앱은 막는다
@pytest.mark.parametrize("name, fn", attacks.ATTACKS)
def test_vulnerable_app_falls(name, fn):
    assert fn(VulnerableApp()), name


@pytest.mark.parametrize("name, fn", attacks.ATTACKS)
def test_secure_app_holds(name, fn):
    assert not fn(SecureApp()), name


def test_secure_app_still_works():
    app = SecureApp()
    uid = app.login("suan", "suan-pass-2027")
    assert uid == 2
    assert app.search(uid, "강의") == ["강의 준비"]
    assert app.get_note(uid, 2)["title"] == "강의 준비"
    assert "&lt;b&gt;" in app.render(4)
    with pytest.raises(ValueError):
        app.register("short", "abc")


# ---------------------------------------------------------------- 비밀번호
def test_password_hash_is_salted_and_verifies():
    a, b = passwords.hash_password("same-password"), passwords.hash_password("same-password")
    assert a != b and a.startswith("scrypt$")
    assert passwords.verify_password("same-password", a)
    assert not passwords.verify_password("Same-password", a)
    assert passwords.weak_hash("x") == passwords.weak_hash("x")


# ---------------------------------------------------------------- 토큰
def test_token_roundtrip_and_tamper():
    t = tokens.sign({"user": "guest", "role": "user"}, KEY, now=1000)
    assert tokens.verify(t, KEY, now=1001)["user"] == "guest"
    head, body, sig = t.split(".")
    forged = tokens._b64(tokens._unb64(body).replace(b'"user"}', b'"admin"}').replace(b'"role": "user"', b'"role": "admin"'))
    with pytest.raises(ValueError, match="서명"):
        tokens.verify(f"{head}.{forged}.{sig}", KEY, now=1001)
    with pytest.raises(ValueError, match="만료"):
        tokens.verify(t, KEY, now=1000 + 3601)
    with pytest.raises(ValueError, match="서명"):
        tokens.verify(t, b"other-key", now=1001)


# ---------------------------------------------------------------- TOTP
def test_totp_matches_rfc6238_vector():
    secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"            # RFC 6238 시험 값 (12345678901234567890)
    assert totp.totp(secret, now=59, digits=8) == "94287082"
    assert totp.totp(secret, now=1111111109, digits=8) == "07081804"


def test_totp_window():
    s = totp.new_secret()
    now = time.time()
    assert totp.verify(s, totp.totp(s, now - 30), now)
    assert not totp.verify(s, totp.totp(s, now - 120), now)


# ---------------------------------------------------------------- 비밀 찾기
def test_scan_finds_and_masks(tmp_path):
    (tmp_path / "config.py").write_text('API_KEY = "sk-' + "a1B2c3D4e5F6g7H8i9J0k" + '"\npassword = "hunter2hunter2"\n')
    (tmp_path / "ok.py").write_text("print('hello')\n")
    found = scan.scan_path(tmp_path)
    assert {r for _, _, r, _ in found} == {"API 키 (sk-…)", "코드 속 비밀번호"}
    assert all("a1B2c3" not in v for *_, v in found)
