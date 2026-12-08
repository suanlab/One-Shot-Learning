"""보안 실습실

  uv run main.py attack            # 두 앱에 공격 여섯 가지를 던져 보고 결과 표
  uv run main.py scan 폴더          # 폴더에서 키 · 비밀번호가 새어 있지 않은지 찾기
  uv run main.py totp              # 2단계 인증 6자리 숫자 만들어 보기
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from seclab import attacks, scan, totp
from seclab.apps import SecureApp, VulnerableApp


def cmd_attack() -> int:
    bad, good = attacks.run(VulnerableApp), attacks.run(SecureApp)
    print(f"{'공격':<24}{'구멍 난 앱':<10}{'막은 앱'}")
    for name in bad:
        print(f"{name:<24}{'✘ 뚫림' if bad[name] else '✔ 막음':<10}{'✘ 뚫림' if good[name] else '✔ 막음'}")
    return 1 if any(good.values()) else 0


def cmd_scan(root: str) -> int:
    found = scan.scan_path(Path(root))
    for f, no, rule, val in found:
        print(f"{f}:{no}  {rule}  {val}")
    print(f"찾음: {len(found)}건")
    return 1 if found else 0


def cmd_totp() -> int:
    s = totp.new_secret()
    print("비밀(QR 코드에 담기는 값):", s[:6] + "…")
    for _ in range(3):
        print(time.strftime("%H:%M:%S"), totp.totp(s), f"(다음 숫자까지 {30 - int(time.time()) % 30}초)")
        time.sleep(1)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("attack")
    s = sub.add_parser("scan")
    s.add_argument("root", nargs="?", default=".")
    sub.add_parser("totp")
    a = p.parse_args(argv)
    return {"attack": cmd_attack, "totp": cmd_totp}.get(a.cmd, lambda: cmd_scan(a.root))()


if __name__ == "__main__":
    sys.exit(main())
