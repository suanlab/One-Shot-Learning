# 스터디 노트 컨테이너 이미지
# 만들기: docker build -t study-notes .        실행: docker run -p 8000:8000 study-notes

# ① 바탕: 파이썬이 들어 있는 작은 리눅스
FROM python:3.13-slim

# ② 패키지 관리자 uv를 공식 이미지에서 복사해 옴
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

WORKDIR /app

# ③ 의존성 먼저: 이 두 파일이 바뀌지 않으면 다음 빌드에서 이 층은 캐시를 씀
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# ④ 코드는 나중에: 자주 바뀌므로 맨 뒤에
COPY app.py ./
COPY static ./static

# ⑤ 관리자(root)가 아닌 사용자로 실행, 데이터는 /data에
RUN useradd --create-home app && mkdir /data && chown app /data
USER app

ENV NOTES_DB=/data/notes.db HOST=0.0.0.0 PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["/app/.venv/bin/python", "app.py"]
