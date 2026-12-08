# security-lab: 보안 실습실

「#17 정보 보안 한번에 끝내기」의 실습 프로젝트입니다. 같은 메모 앱을 **구멍 난 버전**과 **막은 버전** 두 벌로 만들어, 흔한 공격 여섯 가지를 던져 보고 차이를 확인합니다.

> 여기 있는 공격 코드는 이 프로젝트 안의 연습용 앱에만 쓰세요. 허락 없이 남의 시스템에 시도하는 것은 범죄입니다.

| 파일 | 하는 일 |
| --- | --- |
| `seclab/apps.py` | `VulnerableApp`(문자열 SQL · 평문 비밀번호 · 이스케이프 없음 · 주인 확인 없음) · `SecureApp`(자리표시자 · scrypt · `html.escape` · 주인 조건 · 로그인 잠금) |
| `seclab/attacks.py` | SQL 인젝션 2종 · XSS · IDOR · 비밀번호 유출 · 무차별 대입 |
| `seclab/passwords.py` | 소금 + scrypt, 시간 차 없는 비교 |
| `seclab/tokens.py` | JWT와 같은 HMAC 서명 토큰 (만료 · 허용 알고리즘 확인) |
| `seclab/totp.py` | 2단계 인증 6자리 숫자 (RFC 6238 시험 값 통과) |
| `seclab/scan.py` | 코드 · 설정 파일에서 키 · 비밀번호 찾기 (찾은 값은 가려서 출력) |
| `tests/test_security.py` | 테스트 18개: 구멍 난 앱은 뚫리고, 막은 앱은 막는지 |

## 실행
```bash
uv sync --group dev
uv run pytest            # 테스트 18개
uv run main.py attack    # 공격 결과 표
uv run main.py scan .    # 비밀 찾기 (커밋 전에)
uv run main.py totp      # 30초마다 바뀌는 6자리
```
앱은 파이썬 기본 라이브러리만 씁니다(설치할 패키지 없음).
