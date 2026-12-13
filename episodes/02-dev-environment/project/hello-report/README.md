# hello-report: 내 컴퓨터 리포트

#02 개발 환경 한번에 끝내기의 실습 프로젝트입니다.

```bash
cd hello-report
uv run main.py     # 처음 실행하면 uv가 가상환경(.venv)을 만들고 rich를 설치합니다
```

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
