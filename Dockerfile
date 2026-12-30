FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# 코드만 고쳤을 때는 패키지를 다시 받지 않게 먼저 설치한다
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache

COPY *.py ./
COPY static static
COPY laws laws
COPY manual manual

RUN useradd --create-home app && mkdir data && chown app data
USER app
VOLUME /app/data
EXPOSE 8010
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --start-interval=1s \
    CMD ["/app/.venv/bin/python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8010/', timeout=2)"]
CMD ["/app/.venv/bin/uvicorn", "app:main_app", "--factory", "--host", "0.0.0.0", "--port", "8010"]
