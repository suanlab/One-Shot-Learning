# 공공자전거 파이프라인 컨테이너 (#15에서 배운 Dockerfile 그대로)
# 만들기: docker build -t bike-pipeline .
# 실행:   docker run --rm -v bike-data:/data bike-pipeline run --date 2027-04-01

FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app

# 의존성 먼저 (캐시)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 코드는 나중에
COPY main.py ./
COPY bikepipe ./bikepipe

RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV BIKE_ROOT=/data

ENTRYPOINT ["/app/.venv/bin/python", "main.py"]
CMD ["run"]
