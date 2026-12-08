# #17 정보 보안 한번에 끝내기

> 3단계 · 웹·DB·클라우드·데이터 엔지니어링 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/17-security/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/security-lab/](project/security-lab/) (`uv run main.py attack`)

## 이 강의에서 만들 것
같은 「메모 앱」을 구멍 난 버전과 막은 버전 두 벌로 만들고, 내 컴퓨터 안에서 SQL 인젝션 · XSS · IDOR · 비밀번호 유출 · 무차별 대입 공격을 직접 던져 차이를 확인합니다. CIA · STRIDE · 최소 권한, 해시 · AES-GCM · 공개 키 · 전자 서명, scrypt 비밀번호 저장, 세션 · 서명 토큰 · TOTP · OAuth, HTTPS의 키 교환과 인증서 체인, CSRF, 소프트웨어 공급망과 비밀 관리, 로그 탐지와 사고 대응, 프롬프트 인젝션까지 다룹니다. 오늘 배우는 공격은 내 컴퓨터의 연습용 앱에서만 합니다.

## 학습 목표
1. 기밀성 · 무결성 · 가용성으로 「무엇을 지키는지」 말하고, 위협을 체계적으로 찾는다.
2. 해시 · 대칭 암호 · 공개 키 암호 · 전자 서명이 각각 무엇을 지키는지 설명한다.
3. 비밀번호를 안전하게 저장하고, 세션 · 토큰 · 2단계 인증의 원리를 설명한다.
4. HTTPS가 키를 나누고 상대를 확인하는 과정을 설명한다.
5. SQL 인젝션 · XSS · CSRF · IDOR가 왜 생기고 어떻게 막는지 코드로 보인다.
6. 공급망 · 비밀 관리 · 로그 탐지 · AI(프롬프트 인젝션)의 보안 문제를 설명한다.

## 선수 지식
#11 네트워크(HTTP · TLS), #12 데이터베이스(SQL), #14 웹 개발, #15 도커와 클라우드 배포. 해킹 도구나 암호 수학은 몰라도 됩니다. 챕터마다 CS 면접 질문을 정리합니다.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 챕터 1 | |
| 챕터 2 | |
| 챕터 3 | |
